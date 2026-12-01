"""
Cartographie lidar embarquée (REPERE_MAPPING_CARTE_ESTIMEE).

Reprend le travail d'Armand (branche dev du repo, vérifié le 29 nov. 2026,
src/swarm_rescue/solutions/data_types.py et mapping.py) :

- classe OccupancyGrid : copie CONFORME de data_types.OccupancyGrid (grille
  log-odds, incréments +-0.5 clampés à +-5, seuils -0.1 / +0.1, états
  UNKNOWN / FREE / OCCUPIED / UNCERTAIN, conversion monde->grille
  arrondi + centre + padding 100, last_observed par cellule) ;
- classe LidarMapper : même API (get_lidar_hits, get_lidar_empties,
  update_occupancy_grid, max_lidar_range_ = 275 px), avec deux adaptations
  documentées :
  1. skimage.draw.line est remplacé par une rasterisation DDA numpy pure
     (aucune dépendance ajoutée au venv : le notebook doit passer en Run
     All tel quel) ;
  2. l'exploration par frontières (find_frontier_clusters,
     update_frontier_waypoints, select_exploration_waypoint, frontier_mask)
     n'est PAS embarquée : le parcours est fixé par le protocole, seules
     la carte d'occupation et les faces nous intéressent.

Ajout propre au débruiteur « carte estimée » : extraire_faces(grid),
qui tire de la grille des faces lidar (n, c, smin, smax) pour le filtre
AR(1). Le cahier des charges initial prévoyait composantes connexes puis
PCA par composante ; les validations offline l'ont fait évoluer vers un
binning par coordonnée normale, pour deux raisons mesurées :

- les impacts sont épars (un rayon sur deux alimente le mapper : ~19 px
  d'écart à 275 px) : rendre les nappes connexes exigerait une dilatation
  de l'ordre de 20 px, qui fusionnerait des murs distincts et brouillerait
  les jonctions ;
- le plan d'une nappe est la MÉDIANE de ses impacts, pas son bord :
  l'impact reconstruit est le plan du mur plus l'erreur de pose projetée
  sur le rayon, erreur symétrique au fil du temps ; le bord de la nappe
  (essayé en premier) est systématiquement décalé vers l'extérieur.

Pipeline (détail en tête de la section extraction) : cellules OCCUPIED
-> bandes par coordonnée normale -> scission d'un même mur vu des deux
côtés -> médiane pondérée par le nombre de détections -> étendue coupée
aux sauts tangentiels -> face émise du seul côté approché par les rayons
(majoritairement FREE) -> preuve minimale (log-odds max). Faces alignées
aux axes : convention d'étendue du bloc lidar du filtre (s = qx ou qy
selon l'orientation) ; les murs obliques donnent des bandes fragmentaires
rejetées par longueur_min.

Aucune lecture de géométrie de carte, aucun accès à la vérité terrain :
la carte est construite uniquement depuis les mesures lidar et la pose
estimée fournies à update_occupancy_grid.
"""

import math

import numpy as np


# =========================================================================
# OccupancyGrid : copie conforme de data_types.py (branche dev, Armand)
# =========================================================================

class OccupancyGrid:
    """class to hold grid occupancy probabilistic map.
    probability are loggits, so a value of 0 for the log_odds att means 50% proba
    """

    MIN_LOG_ODDS = -5.0
    MAX_LOG_ODDS = 5.0

    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2
    UNCERTAIN = 3

    FREE_THRESHOLD = -0.1
    OCCUPIED_THRESHOLD = 0.1

    def __init__(self, width=2000, height=2000, pos_hit_increment=0.5,
                 neg_hit_increment=0.5):
        self.width = width + 100  # padding for values outside due to noise
        self.height = height + 100

        # arrays holding our values
        self.log_odds = np.zeros((self.width, self.height), dtype=np.float32)
        self.last_observed = np.full((self.width, self.height), -np.inf,
                                     dtype=np.float64)

        self.log_odd_plus = pos_hit_increment
        self.log_odd_minus = neg_hit_increment

    def update_log_odds(self, x, y, pos_hit, timestep):
        """Update evidence and observation time for valid cells."""
        if not np.isfinite(timestep) or timestep < 0:
            raise ValueError("Observation timestep must be finite and nonnegative")

        grid_x, grid_y, in_bounds = self.world_to_grid(x, y)

        if not np.any(in_bounds):
            return False

        indices = grid_x[in_bounds], grid_y[in_bounds]
        increment = self.log_odd_plus if pos_hit else -self.log_odd_minus

        np.add.at(self.log_odds, indices, increment)

        self.log_odds[indices] = np.clip(
            self.log_odds[indices],
            self.MIN_LOG_ODDS,
            self.MAX_LOG_ODDS,
        )
        self.last_observed[indices] = timestep

        return True

    def world_to_grid(self, x, y):
        """Convert world coordinates to grid indices and an in-bounds mask.

        Invalid entries receive placeholder indices (0, 0).
        """
        world_x, world_y = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
        )

        grid_x = np.rint(world_x) + self.width // 2
        grid_y = np.rint(world_y) + self.height // 2

        in_bounds = (
            np.isfinite(grid_x)
            & np.isfinite(grid_y)
            & (grid_x >= 0)
            & (grid_x < self.width)
            & (grid_y >= 0)
            & (grid_y < self.height)
        )

        grid_x = np.where(in_bounds, grid_x, 0).astype(np.intp)
        grid_y = np.where(in_bounds, grid_y, 0).astype(np.intp)

        return grid_x, grid_y, in_bounds

    def classify_cells(self):
        """Label unseen cells UNKNOWN and observed, ambiguous cells UNCERTAIN."""
        states = np.full(
            self.log_odds.shape,
            self.UNKNOWN,
            dtype=np.uint8,
        )

        observed = np.isfinite(self.last_observed)
        states[observed] = self.UNCERTAIN
        states[observed & (self.log_odds < self.FREE_THRESHOLD)] = self.FREE
        states[observed & (self.log_odds > self.OCCUPIED_THRESHOLD)] = self.OCCUPIED

        return states


# =========================================================================
# LidarMapper : adapté de mapping.py (branche dev, Armand)
# =========================================================================

def _lignes_bresenham(x0, y0, x1, y1):
    """Cellules de la ligne (x0, y0) -> (x1, y1), rasterisation numpy.

    Remplace skimage.draw.line (aucune dépendance ajoutée). DDA par axe
    dominant : pas de 1 le long de l'axe dominant, coordonnée mineure
    arrondie, ligne 8-connexe sans trou. Renvoie deux tableaux (xs, ys)
    des cellules traversées, extrémités comprises, vectorisé par rayon.
    """
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx, dy = x1 - x0, y1 - y0
    n = max(abs(dx), abs(dy))
    if n == 0:
        return np.array([x0]), np.array([y0])
    t = np.arange(n + 1)
    if abs(dx) >= abs(dy):
        xs = x0 + (1 if dx > 0 else -1) * t
        ys = np.rint(y0 + dy * (t / n)).astype(np.int64)
    else:
        ys = y0 + (1 if dy > 0 else -1) * t
        xs = np.rint(x0 + dx * (t / n)).astype(np.int64)
    return xs.astype(np.int64), ys


class LidarMapper:
    """Carte des murs construite en vol depuis les impacts lidar (Armand).

    Seule la grille d'occupation est utilisée par le débruiteur : les
    méthodes d'exploration par frontières de la version dev ne sont pas
    embarquées (le parcours est fixé par le protocole).
    """

    def __init__(self, map_size=(2000, 2000)):
        self.lidar_map_ = set()   # pixels durs avec dilatation 3x3 (Armand)
        self.occupancy_grid_ = OccupancyGrid(*map_size)
        self.max_lidar_range_ = 275  # portée utile du mapper (px)
        self.map_size_ = map_size
        self.drone_spawn_position = None

    def get_lidar_hits(self, drone_position, yaw, ranges, angles):
        """get the lidar hits, as pixels. Only returns positive hits !
        """
        if ranges is None:
            return np.empty((0, 2), dtype=int)

        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        # seuil du mapper : 275 px (le filtre, lui, coupe à 295 px)
        valid = np.isfinite(ranges) & (ranges > 0) & (ranges <= self.max_lidar_range_)

        bearings = yaw + angles[valid]
        directions = np.column_stack((np.cos(bearings), np.sin(bearings)))
        hits = drone_position + ranges[valid, None] * directions
        pixels = np.rint(hits).astype(int)

        return pixels

    def get_lidar_empties(self, drone_position, yaw, ranges, angles):
        if ranges is None:
            return np.empty((0, 2), dtype=int)

        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        # we get rays that are of beyond the max range
        valid = np.isfinite(ranges) & (ranges > self.max_lidar_range_)

        bearings = yaw + angles[valid]
        directions = np.column_stack((np.cos(bearings), np.sin(bearings)))
        empties = drone_position + self.max_lidar_range_ * directions
        return np.rint(empties).astype(int)

    def update_lidar_map(self, drone_position, yaw, ranges, angles):
        """updates the drone's internal map by adding pixels and their immediate
        surrounding pixels as hard pixels in the drone's map. Hard limit of 275 px rays
        (conservé tel quel : non utilisé par le débruiteur, qui lit la grille).
        """
        if (self.drone_spawn_position is None and
                drone_position is not None):
            self.drone_spawn_position = np.asarray(drone_position)

        pixels = self.get_lidar_hits(drone_position, yaw, ranges, angles)

        for x, y in pixels:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.lidar_map_.add((x + dx, y + dy))

    def update_occupancy_grid(self, drone_position, yaw, ranges, angles,
                              timestep, offset_monde=None):
        """Update ray evidence and record the simulation timestep for observed cells.

        Pour chaque impact : les cellules de la ligne drone->impact sont
        marquées libres (log-odds négatif), l'impact lui-même est marqué
        occupé (log-odds positif). Les rayons sans contact (au-delà de
        275 px) marquent libres toutes les cellules jusqu'à 275 px.

        offset_monde (2-éléments, optionnel) : translation ajoutée à CHAQUE
        impact avant son écriture dans la grille. Le débruiteur y passe le
        différentiel GPS du pas (gps - estimation) : l'impact reconstruit
        « mur + erreur de pose » devient « mur + biais GPS du pas », la
        grille est ainsi posée dans le repère du biais GPS (qui varie
        lentement et se moyenne par la médiane d'extraction) au lieu du
        repère de l'erreur de pose instantanée (qui dérive avec le filtre
        et verrouille la circularité carte-estimation). Sans GPS (zone
        noire), le dernier différentiel connu est réutilisé.
        """
        if ranges is None:
            return
        drone_position = np.asarray(drone_position, dtype=float)
        if offset_monde is not None:
            offset_px = np.rint(np.asarray(offset_monde,
                                           dtype=float)).astype(int)
        else:
            offset_px = None
        drone_x, drone_y = np.rint(drone_position).astype(int)

        # accumule toutes les cellules de toutes les lignes, puis une seule
        # mise à jour np.add.at par nature (libre / occupé) : le coût par
        # pas reste constant et bas.
        libres_x = []
        libres_y = []
        occupes_x = []
        occupes_y = []

        pixels = self.get_lidar_hits(drone_position, yaw, ranges, angles)
        if offset_px is not None and len(pixels):
            pixels = pixels + offset_px
        for pixel in pixels:
            xs, ys = _lignes_bresenham(drone_x, drone_y, pixel[0], pixel[1])
            if len(xs) > 1:
                libres_x.append(xs[:-1])
                libres_y.append(ys[:-1])
            occupes_x.append(xs[-1:])
            occupes_y.append(ys[-1:])

        empty_endpoints = self.get_lidar_empties(drone_position, yaw,
                                                  ranges, angles)
        for end_x, end_y in empty_endpoints:
            xs, ys = _lignes_bresenham(drone_x, drone_y, end_x, end_y)
            libres_x.append(xs)
            libres_y.append(ys)

        if libres_x:
            lx = np.concatenate(libres_x)
            ly = np.concatenate(libres_y)
            self.occupancy_grid_.update_log_odds(lx, ly, pos_hit=False,
                                                timestep=timestep)
        n_impacts = 0
        if occupes_x:
            ox = np.concatenate(occupes_x)
            oy = np.concatenate(occupes_y)
            self.occupancy_grid_.update_log_odds(ox, oy, pos_hit=True,
                                                timestep=timestep)
            n_impacts = len(ox)
        return n_impacts


# =========================================================================
# Extraction de faces pour le filtre AR(1)
# =========================================================================
#
# extraire_faces(grid) tire de la grille des faces lidar (n, c, smin, smax)
# en coordonnées monde, pour filtre.set_faces().
#
# Méthode (leçons des validations offline, projet swarm-rescue) :
#
# - les impacts lidar reconstruits (pose estimée + distance mesurée) sont
#   le plan du mur PLUS l'erreur de pose projetée sur le rayon : une nappe
#   de quelques px de chaque côté du plan. L'erreur de pose (biais GPS
#   AR(1) ou erreur du filtre) est symétrique au fil du temps : le bon
#   estimateur du plan est la MÉDIANE des impacts, pas leur bord. Le bord
#   (essayé en premier) est systématiquement décalé vers l'extérieur de
#   la nappe ;
# - les impacts sont épars (un rayon sur deux : ~19 px d'écart à 275 px,
#   bruit et erreurs de pose les dispersent encore) : une extraction par
#   composantes connexes exigerait une dilatation si grosse qu'elle
#   fusionnerait des murs distincts et brouillerait les jonctions. On
#   binne donc directement les cellules OCCUPIED par coordonnée normale
#   (bandes de bin_px) : chaque bande de cellules = un plan de mur
#   candidat, aucune connectivité n'est requise ;
# - un mur vu des DEUX côtés (paroi épaisse) donne deux nappes proches :
#   elles sont scindées au plus grand saut de coordonnée normale si ce
#   saut est net (>= 5 px) ;
# - l'étendue (smin, smax) le long du mur est découpée aux sauts
#   tangentiels (> u_gap_max) pour ne pas fusionner deux murs alignés
#   mais disjoints (portail), puis rognée aux quantiles 2 % / 98 % pour
#   ignorer les cellules isolées ;
# - chaque face n'est émise que du côté où les rayons l'ont approchée
#   (cellules majoritairement FREE au-delà de la nappe) : les faces côté
#   mur, côté UNKNOWN, ne sont jamais émises, et une nappe « fantôme »
#   (impacts décalés au-delà d'un mur pendant un transitoire d'estimation,
#   jamais retraversés) est rejetée ;
# - preuve minimale : le log-odds maximum de la face (au moins deux
#   impacts nets) ;
# - faces alignées aux axes uniquement : c'est la convention d'étendue du
#   bloc lidar du filtre (s = qx ou qy selon l'orientation), et les murs
#   des cartes du protocole sont alignés aux axes ; un mur oblique donne
#   des bandes fragmentaires rejetées par longueur_min.
#
# Aucune lecture de géométrie de carte, aucun accès à la vérité terrain :
# la carte est construite uniquement depuis les mesures lidar et la pose
# estimée fournies à update_occupancy_grid.


def _mediane_ponderee(vals, poids):
    """Médiane pondérée par le nombre de détections (log-odds / 0.5)."""
    ordre = np.argsort(vals)
    v = vals[ordre]
    p = np.cumsum(poids[ordre])
    return float(v[np.searchsorted(p, 0.5 * p[-1])])


def _scinde_normal(v):
    """Scinde un nuage de cellules en deux sous-nappes au plus grand saut
    de coordonnée normale : deux plans d'un même mur vu des deux côtés,
    fusionnés dans une seule bande, se séparent là.

    Renvoie une liste de tableaux d'indices relatifs au nuage.
    """
    n = len(v)
    if n < 8:
        return [np.arange(n)]
    vs = np.sort(v)
    ecarts = np.diff(vs)
    i = int(np.argmax(ecarts))
    if ecarts[i] < 5.0:
        return [np.arange(n)]
    if min(i + 1, n - i - 1) < max(4, 0.3 * n):
        return [np.arange(n)]
    ordre = np.argsort(v)
    return [ordre[:i + 1], ordre[i + 1:]]


def _runs_tangents(u, gap_max):
    """Runs d'indices le long de la tangente, séparés aux sauts > gap_max."""
    ordre = np.argsort(u)
    if len(u) < 2:
        return [ordre]
    ruptures = np.nonzero(np.diff(u[ordre]) > gap_max)[0]
    bornes = np.concatenate(([-1], ruptures, [len(u) - 1]))
    return [ordre[bornes[k] + 1:bornes[k + 1] + 1]
            for k in range(len(bornes) - 1)]


def _cote_libre(states, grid, u_coords, plane, direction, normal_y,
                *, profondeurs=(9, 11, 13), offsets=(-6, 0, 6),
                n_vu_min=5, frac=0.5, u_lo=-np.inf, u_hi=np.inf):
    """True si les cellules au-delà du plan (côté direction, le long de
    la normale) sont majoritairement FREE : la face a été approchée par
    ses propres rayons de ce côté. Une nappe fantôme (impacts décalés
    au-delà d'un mur) a ce côté UNKNOWN, une face côté mur aussi :
    rejetées l'une et l'autre.
    """
    gx0, gy0 = grid.width // 2, grid.height // 2
    n_libre = n_vu = 0
    for uu in u_coords:
        for k in profondeurs:
            vv = plane + direction * k
            for du in offsets:
                u2 = uu + du
                if not (u_lo <= u2 <= u_hi):
                    continue
                if normal_y:
                    gi = int(round(u2)) + gx0     # u = x, v = y
                    gj = int(round(vv)) + gy0
                else:
                    gi = int(round(vv)) + gx0     # u = y, v = x
                    gj = int(round(u2)) + gy0
                if not (0 <= gi < grid.width and 0 <= gj < grid.height):
                    continue
                etat = states[gi, gj]
                if etat == grid.UNKNOWN:
                    continue
                n_vu += 1
                if etat == grid.FREE:
                    n_libre += 1
    if n_vu < n_vu_min:
        return False
    return n_libre >= frac * n_vu


def _faces_orientation(states, grid, wx, wy, lo, poids, *, normal_y,
                       bin_px, u_gap_max, longueur_min, run_cells_min,
                       seuil_preuve, strip_cells_min, bin_cells_min,
                       bin_cluster_min, u_spread_min, v_spread_max):
    """Faces d'une orientation (normal_y : normale selon y, faces
    horizontales ; sinon selon x, faces verticales).

    Une bande (bin de coordonnée normale) n'est éligible que si elle
    contente assez de cellules ET si ces cellules s'étendent le long de
    la tangente : les cellules d'un mur PERPENDICULAIRE, vues par la
    tranche, s'alignent bande après bande et chaîneraient sinon des
    bandes sans plan commun (panne observée : une « face » médiane au
    milieu de la carte, MSE x20).
    """
    if normal_y:
        v, u = wy, wx
    else:
        v, u = wx, wy
    if len(v) < strip_cells_min:
        return []
    vmin = float(v.min())
    b = ((v - vmin) // bin_px).astype(np.int64)
    nb = int(b.max()) + 1
    ordre = np.argsort(b, kind="stable")
    b_trie = b[ordre]
    bornes = np.searchsorted(b_trie, np.arange(nb + 1))

    counts = np.bincount(b, minlength=nb).astype(float)
    umin = np.full(nb, np.inf)
    umax = np.full(nb, -np.inf)
    np.minimum.at(umin, b, u)
    np.maximum.at(umax, b, u)
    eligibles = (counts >= bin_cells_min) & (umax - umin >= u_spread_min)
    # une bande éligible doit encore contenir un CLUSTER tangentiel de
    # cellules (>= bin_cluster_min cellules à moins de u_gap_max le long de
    # la tangente) : des cellules éparses venant de murs DIFFÉRENTS mais
    # tombant dans la même bande (impacts obliques sur les parois d'un
    # couloir) satisfont nombre et étendue, mais jamais le cluster ; sans
    # ce filtre elles chaînent les bandes les unes aux autres et la bande
    # chaînée, trop étalée en coordonnée normale, emporte les vraies
    # nappes dans son rejet (panne observée).
    if bin_cluster_min > 1:
        for k in np.nonzero(eligibles)[0]:
            us = np.sort(u[b == k])
            trous = np.nonzero(np.diff(us) > u_gap_max)[0]
            bornes_cl = np.concatenate(([-1], trous, [len(us) - 1]))
            taille = max(bornes_cl[j + 1] - bornes_cl[j]
                         for j in range(len(bornes_cl) - 1))
            if taille < bin_cluster_min:
                eligibles[k] = False
    idx_elig = np.nonzero(eligibles)[0]
    if len(idx_elig) == 0:
        return []

    faces = []
    ruptures = np.nonzero(np.diff(idx_elig) > 1)[0]
    for groupe_bins in np.split(idx_elig, ruptures + 1):
        b1, b2 = int(groupe_bins[0]), int(groupe_bins[-1])
        sel = ordre[bornes[b1]:bornes[b2 + 1]]
        if len(sel) < strip_cells_min:
            continue
        v_sel = v[sel]
        for grp in _scinde_normal(v_sel):
            if len(grp) < strip_cells_min:
                continue
            idx = sel[grp]
            v_g = v[idx]
            q02v, q98v = np.quantile(v_g, (0.02, 0.98))
            if q98v - q02v > v_spread_max:
                continue        # nappe étalée : pas un plan unique
            plane = _mediane_ponderee(v_g, poids[idx])
            u_g = u[idx]
            lo_g = lo[idx]
            for run in _runs_tangents(u_g, u_gap_max):
                if len(run) < run_cells_min:
                    continue
                ur = u_g[run]
                q02, q98 = np.quantile(ur, (0.02, 0.98))
                if q98 - q02 < longueur_min:
                    continue
                if lo_g[run].max() < seuil_preuve:
                    continue
                ech = ur[::3]
                if _cote_libre(states, grid, ech, plane, +1.0, normal_y,
                               u_lo=q02 - 6.0, u_hi=q98 + 6.0):
                    if normal_y:
                        faces.append((0.0, 1.0, plane, float(q02), float(q98)))
                    else:
                        faces.append((1.0, 0.0, plane, float(q02), float(q98)))
                if _cote_libre(states, grid, ech, plane, -1.0, normal_y,
                               u_lo=q02 - 6.0, u_hi=q98 + 6.0):
                    if normal_y:
                        faces.append((0.0, -1.0, -plane, float(q02), float(q98)))
                    else:
                        faces.append((-1.0, 0.0, -plane, float(q02), float(q98)))
    return faces


def _fusionne_faces(faces, tol_c=2.0, tol_s=2.0):
    """Fusionne les faces quasi identiques (même normale, plans à moins de
    tol_c, étendues qui se chevauchent) : union des étendues, c pondéré
    par la longueur. Deux bandes voisines peuvent mordre l'une sur
    l'autre et émettre deux fois la même face."""
    if not faces:
        return []
    fusion = []
    for f in faces:
        nx, ny, c, smin, smax = f
        place = False
        for g in fusion:
            if g[0] != nx or g[1] != ny:
                continue
            if abs(g[2] - c) > tol_c:
                continue
            if min(smax, g[4]) - max(smin, g[3]) < -tol_s:
                continue
            lg = g[4] - g[3]
            lf = smax - smin
            g[2] = (g[2] * lg + c * lf) / (lg + lf)
            g[3] = min(g[3], smin)
            g[4] = max(g[4], smax)
            place = True
            break
        if not place:
            fusion.append([nx, ny, c, smin, smax])
    return [tuple(f) for f in fusion]


def extraire_faces(grid, *, bin_px=2.0, u_gap_max=28.0, longueur_min=18.0,
                   seuil_preuve=1.5, strip_cells_min=10, run_cells_min=4,
                   bin_cells_min=3, bin_cluster_min=3,
                   u_spread_min=12.0, v_spread_max=40.0,
                   faces_max=250, timestep=None, tau_recence=200.0,
                   age_max=None, poids_uniforme=True):
    """Faces lidar (n, c, smin, smax) depuis la grille d'occupation.

    Cellules OCCUPIED -> bandes par coordonnée normale -> médiane pondérée
    par plan -> étendue découpée aux sauts tangentiels -> face émise du
    seul côté approché par les rayons (majoritairement FREE). Coût de
    quelques ms, appelée périodiquement par le drone.
    """
    states = grid.classify_cells()
    occ = states == grid.OCCUPIED
    if not occ.any():
        return []
    gx, gy = np.nonzero(occ)
    wx = (gx - grid.width // 2).astype(float)
    wy = (gy - grid.height // 2).astype(float)
    lo = grid.log_odds[gx, gy]
    # Poids d'une cellule pour la médiane du plan. Uniforme (v10) : le
    # pondération par log-odds donnait aux cellules vues pendant les
    # arrêts de dwell (drone stationnaire, mêmes rayons ~50 pas de suite,
    # saturation lo = 5, poids 10) un rapport de force de 10:1 sur les
    # cellules de transit (poids 1) : la médiane tombait sur le biais GPS
    # b de L'ÉPOQUE DU DWELL (mesuré : face sud à -400 = mur - 390 +
    # b(dwell) ≈ -10, faces x à -696 = -690 + b_x(dwell)), au lieu de
    # moyenner b sur toutes les époques d'écriture (b est un processus
    # AR(1) zéro-moyen : la médiane uniforme des cellules, chacune portant
    # le b de sa dernière écriture, converge vers le mur).
    if poids_uniforme:
        poids = np.ones_like(lo)
    else:
        poids = np.clip(lo, 0.5, 5.0) / 0.5
    if timestep is not None:
        age = np.maximum(timestep - grid.last_observed[gx, gy], 0.0)
        poids = poids * np.exp(-age / float(tau_recence))
        if age_max is not None:
            # Obsolescence : une nappe vue pour la dernière fois il y a
            # plus de age_max pas porte le biais GPS de CETTE époque (tau
            # ~50 pas) : sa médiane, même re-basée, traîne une erreur
            # ~±5-7 px. Les murs hors de vue ne servent de toute façon
            # aucune raie : on les retire plutôt que d'ancrer dessus au
            # retour dans leur couloir.
            frais = age <= float(age_max)
            if not frais.all():
                gx, gy = gx[frais], gy[frais]
                wx, wy = wx[frais], wy[frais]
                lo = lo[frais]
                poids = poids[frais]

    communs = dict(bin_px=bin_px, u_gap_max=u_gap_max,
                   longueur_min=longueur_min, seuil_preuve=seuil_preuve,
                   strip_cells_min=strip_cells_min,
                   run_cells_min=run_cells_min,
                   bin_cells_min=bin_cells_min,
                   bin_cluster_min=bin_cluster_min,
                   u_spread_min=u_spread_min,
                   v_spread_max=v_spread_max)
    faces = _faces_orientation(states, grid, wx, wy, lo, poids,
                                normal_y=True, **communs)
    faces += _faces_orientation(states, grid, wx, wy, lo, poids,
                                normal_y=False, **communs)
    faces = _fusionne_faces(faces)
    if len(faces) > int(faces_max):
        faces.sort(key=lambda f: -(f[4] - f[3]))
        faces = faces[:int(faces_max)]
    return faces

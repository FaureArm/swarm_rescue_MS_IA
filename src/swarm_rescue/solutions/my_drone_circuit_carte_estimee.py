"""
Drone « carte estimée » du protocole (REPERE_DRONE_CARTE_ESTIMEE).

MyDroneCircuitCarteEstimee hérite de MyDroneCircuitAR1 : le protocole
(détection des checkpoints sur la position réelle, arrêts du tour 1,
enchaînement des tours) et la trajectoire sont STRICTEMENT IDENTIQUES, et
le filtre reste PASSIF. Ce qui change par rapport au notebook de
référence : les faces lidar du filtre ne sont plus lues dans les fichiers
de cartes (au concours, la carte est inconnue). Le drone construit en vol
une carte des murs avec le LidarMapper d'Armand (branche dev, embarqué
dans mapping_carte_estimee.py), puis extrait périodiquement de cette carte
des faces (n, c, smin, smax) qu'il passe au filtre par filtre.set_faces
(seule modification structurelle de debruiteur_ar1.py).

Ordre exact d'un pas dans control() :

1. le protocole (MyDroneCircuit.control, piloté sur la position réelle)
   renvoie la commande courante u_t : inchangé ;
2. lecture UNIQUE des capteurs du pas (le cache capteur du simulateur
   rend les lectures pures) : GPS, compas, odomètre, lidar une seule
   fois, duquel le mapper et le filtre prélèvent chacun leur sous-échant
   illon et appliquent leur propre seuil (mapper : 275 px, filtre :
   295 px) ;
3. tous les EXTRACTION_PERIOD pas : extraction des faces depuis la
   grille (cellules OCCUPIED -> composantes connexes -> PCA) et
   filtre.set_faces(faces) ;
4. si le filtre est initialisé : mapper.update_occupancy_grid(
   position_estimee, cap_estime, ranges, angles, timestep) où
   position_estimee / cap_estime sont l'estimation COURANTE du filtre
   (jamais la position réelle, jamais le GPS brut). La rétroaction
   carte-estimation est assumée : les distances lidar sont des mesures
   réelles, indépendantes de l'erreur d'état, l'ancrage corrige la dérive
   au lieu de la valider ;
5. filtre.step(...) avec les faces courantes, puis journalisation.

Au premier pas la grille est vide : liste de faces vide, le bloc lidar du
filtre ne s'active pas, le filtre tourne en GPS + odomètre + compas
jusqu'à ce que les premiers murs soient cartographiés. Transitoire
normal, pas un bug.

Variante de diagnostic (paramètre module MAPPER_SUR_GPS_BRUT = True) : le
mapper est alimenté par le GPS brut et le compas mesuré (et ne met rien à
jour dans les zones sans GPS), pour mesurer le coût de la circularité
par rapport à l'alimentation par l'estimation.

Journal : journal_filtre, une ligne par appel à control(), alignée ligne
à ligne avec drone.log : (t, ex, ey, gx, gy, tx, ty, nb_faces, cout_ms).
Les sept premières colonnes sont celles du notebook de référence ; les
deux dernières (nombre de faces courantes, coût de calcul du pas en ms)
sont additionnelles.

Aucune lecture de géométrie de carte, aucun sous-ensemble des classes
MapCircuit* : ni le mapper ni le filtre ne reçoivent quoi que ce soit des
fichiers de cartes. La position réelle n'est lue que pour la journalisation
du protocole, si le garde-fou officiel l'autorise (comme MyDroneCircuitAR1).
"""

import time
from collections import deque

import math

import numpy as np

from swarm_rescue.solutions.debruiteur_ar1 import FiltreBiaisAR1  # noqa: F401
from swarm_rescue.solutions.mapping_carte_estimee import (
    LidarMapper, extraire_faces, _fusionne_faces)
from swarm_rescue.solutions.my_drone_circuit_ar1 import (
    MyDroneCircuitAR1, RAY_STEP)

# --- réglages posés par configurer_drone() avant la construction de la carte
FILTRE_KWARGS = {}          # paramètres du filtre AR(1) (sigma_a, kappa_odo...)
FILTRE_FACES_STATIQUES = []  # toujours vide : faces construites en vol
MAPPER_TAILLE = (2000, 2000)   # taille de la grille d'occupation (px)
MAPPER_RAY_STEP = 2            # un rayon sur MAPPER_RAY_STEP alimente le mapper
MAPPER_DEBUT = 90              # pas à partir duquel le mapper s'alimente :
                               # avant, le filtre n'a pas encore convergé
                               # (GPS + odomètre + compas), et des impacts
                               # décalés posés tôt pollueraient la grille
EXTRACTION_PERIOD = 50         # périodicité de l'extraction de faces (pas)
EXTRACTION_KWARGS = {}         # dilatation, longueur_min, ratio_max, angle_max
MAPPER_SUR_GPS_BRUT = False     # diagnostic : mapper alimenté par GPS brut
# Correction de mode commun GPS des faces extraites (défaut : activée).
# Pourquoi : la carte est reconstruite depuis l'estimation du filtre ; une
# erreur de pose lente (le biais GPS met ~600-900 pas à être absorbé par
# l'état de biais du filtre) s'imprime donc dans les plans extraits, le
# filtre s'ancre sur ces plans, et l'erreur de pose se transfère au biais
# d'état : carte, filtre et biais deviennent cohérents ENSEMBLE, décalés
# d'un même vecteur, et AUCUNE mesure interne ne voit ce décalage (seul le
# GPS, mesure absolue, le voit, et son information verse précisément dans
# le biais d'état). Verrou mesuré offline : le décalage initial (celui du
# début du vol) reste figé toute la course, gain vs GPS brut négatif sur
# la moitié des graines. La correction retranche des faces ce décalage
# commun. DEUX mécanismes ont été essayés :
#  (1) correction des plans à l'EXTRACTION par la médiane récente de
#      (GPS - estimation) sur une fenêtre glissante : elle oscille — la
#      fenêtre courte (50-100 pas) suit le bruit du biais GPS (±5 px),
#      la fenêtre longue (300) prend du retard sur les sauts de repère
#      des tampons et sur les dérives, l'overshoot entretient des
#      excursions de ±28 px mesurées (MSE 232, gain -188) ;
#  (2) retenu : correction à l'INSERTION — chaque impact reçoit le
#      différentiel GPS du pas courant, (gps - estimation) : l'impact
#      reconstruit « mur + erreur de pose » devient « mur + biais GPS du
#      pas ». Le repère de la grille devient celui du biais GPS, qui
#      dérive lentement (AR(1), tau ~50 pas) et se moyenne par la
#      médiane d'extraction (~±2-3 px). La correction est continue, sans
#      fenêtre, sans saut aux permutations de tampons. Pendant une zone
#      sans GPS, le dernier différentiel connu est maintenu.
# Correction à l'insertion par le différentiel GPS passe-haut. Chaque
# impact reconstruit vaut « mur + erreur de pose » ; on lui ajoute
# (o(s) - ō(s)) où o(s) = gps(s) - est(s) et ō = médiane des o sur les
# derniers REPÈRE_FENETRE pas. L'impact devient « mur + b(s) - b̄(s) » :
# toute la partie LENTE du biais GPS (celle qui dure plus que la fenêtre)
# est laissée dans le plan, commune à toutes les faces, tandis que la
# partie rapide (celle qui déphase les époques d'observation de murs
# différents) est retranchée. Sans ce passe-haut, la carte se GAUCHIT :
# chaque face porte le b̄ de SES époques de preuve (mesuré carte 2 : face
# sud à -401.5 (b̄ ≈ -11 vers t=100), face nord à +388.5 (b̄ ≈ -1.5 vers
# t=200) : 13 px d'écart entre deux murs vraiment distants de 10 px), et
# le filtre, ancré sur l'ensemble, prend une erreur intermédiaire.
# Avec le passe-haut, toutes les faces partagent le même repère lent
# b̄(fenêtre) : carte rigide, boucle naturellement stable (e suit b̄ avec
# un retard ~fenêtre/2), aucune correction d'extraction nécessaire.
CORRECTION_INSERTION_GPS = True
REPÈRE_FENETRE = 300
# Re-basage des plans à l'EXTRACTION (fenêtre COURTE) : chaque plan extrait
# est décalé par la médiane des derniers CORRECTION_EXTRACTION_FENETRE
# différentiels (gps - est). Complément indispensable de la correction
# d'insertion : celle-ci fixe le repère de la grille sur b̄(époques
# d'impact), mais chaque plan garde le b̄ du moment de sa preuve (retard
# ~100-150 pas, le biais GPS AR(1) de tau~50 dérive de ±5-7 px pendant ce
# temps : MSE plafonnée à 55-65 mesuré). Le re-basage court (50 pas)
# ré-indexe TOUS les plans — vus récemment ou pas, la couverture est
# préservée — sur le b̄ courant : retard ~25 pas, erreur résiduelle
# ~±4.5 px. Fenêtre longue interdite (essai 300 : overshoot, excursions
# ±28 px) : elle doit rester de l'ordre du tau du biais.
CORRECTION_EXTRACTION_GPS = False

# Engagement des faces SEULEMENT sans GPS (v14). Mesuré sur carte 2
# (minisim, seed 20261129) : plancher GPS+odomètre+compas sans aucune
# face = MSE 42.93 (gain +1.47 vs GPS brut 44.40) ; TOUTE configuration
# où les faces restent actives en zone GPS est PIRE (54 à 77) : la jauge
# des faces (médiane du biais GPS des époques d'écriture du mur,
# ±4-8 px, + empoisonnement caisses, ex. face îlet-est à 525 au lieu de
# 540) déplace le point fixe du filtre (e = jauge locale, b̂ absorbe
# b - jauge) et le tiré de guerre 46 rayons/pas contre 1 GPS fait perdre
# la séparation p/b de l'odomètre. Hors zone sans GPS, au contraire,
# la carte remplace la dérive de l'estimation morte (odomètre seul,
# ±20-60 px sur une longue zone) par sa jauge (±4-8) : c'est le pont
# carte-estimation du protocole. Le drone connaît l'état du GPS à chaque
# pas : faces engagées si gps absent, retirées sinon.
FACES_SEULEMENT_SANS_GPS = True
# v16 : si True (v15), le mapper est gelé en zone sans GPS (aucune
# écriture, offset d'insertion périmé). Si False, le mapper écrit aussi
# en zone avec le dernier offset connu : la carte suit l'avancée du
# drone dans la bande (vague progressive d'ancrage), au risque de suivre
# sa dérive si les faces ne tiennent pas.
MAPPER_GEL_EN_ZONE = True
# v17 : si le mapper écrit en zone (MAPPER_GEL_EN_ZONE=False), ne le
# faire qu'après ce nombre de pas CONSÉCUTIFS sans GPS. Les traversées
# courtes (plusieurs dizaines de pas) restent en dead-reckoning pur :
# leur dérive est faible et l'écriture à offset périmé ne polluerait
# que la carte (mesuré carte 6 : gel 102, dégel brut 149). Les longues
# bandes dépassent le seuil et la vague d'ancrage progressive se
# construit avec un offset d'entrée propre (dérive faible au seuil).
VAGUE_RETARD = 60            # 0 = dégel immédiat (v16)
# Calibration de chaque face par SES propores rayons appariés (v7).
# Pour une face (n, c) et un rayon mesuré d depuis l'estimation courante
# (p, psi) : d_pred = (c - n.p) / (n.u). L'innovation i = d - d_pred
# vaut (erreur du plan) - (erreur de pose projetée). Sa médiane sur les
# rayons de la face, multipliée par w = n.u, donne le décalage à
# retrancher du plan pour que la face coïncide avec la position DU MUR
# TELLE QUE LA VOIT L'ESTIMATION. Conséquences :
#  - une face ne peut plus devenir un attracteur local décalé (le verrou
#    de la face sud à -398, auto-entretenue : l'ancrage dessus plaçait
#    l'estimation à -8, qui réécrivait des impacts à -398) : elle est
#    ramenée sur son mur à chaque extraction ;
#  - la carte cesse de contredire le GPS : le biais d'état AR(1) du
#    filtre suit à nouveau le biais GPS réel (aucune contradiction à
#    absorber), l'erreur de pose redevient celle du GPS+odomètre+compas
#    seuls, ~±2-3 px ;
#  - pendant une zone sans GPS, carte et estimation se soutiennent
#    mutuellement (i ~ 0) : l'estimation est tenue absolument par la
#    carte, c'est le pont recherché.
CALIBRATION_FACES_LIDAR = False
CORRECTION_EXTRACTION_FENETRE = 10 ** 9   # toute l'historique
# Gain du re-basage d'extraction. Sans le passe-haut d'insertion, κ = 1
# faisait osciller l'erreur (la grille ne suivait pas e, la boucle était
# de gain -1 : ±10-20 px d'alternance, MSE 120-370 mesuré). AVEC le
# passe-haut, la grille suit e (chaque impact contient +e(s)) : la boucle
# devient e_new = (1-κ)·e + κ·b̄(fenêtre), monotone, κ = 1 converge en une
# extraction et l'erreur cible devient b̄(fenêtre) : l'écart résiduel au
# biais GPS courant est la dérive de b pendant ~fenêtre/2 pas.
CORRECTION_EXTRACTION_GAIN = 1.0
# Double tampon de la grille : deux grilles alimentées en parallèle, permutées
# toutes les REBUILD_PERIOD pas, celle qui sort étant réinitialisée.
# Pourquoi : une grille qui ne s'oublie pas garde pour toujours (1) les
# nappes « fantômes » posées pendant les épisodes de forte erreur de pose
# (elles flottent à 10-30 px d'un vrai mur, côté couloir, et leurs rayons
# obliques passent la porte de 15 px du filtre : dérive mesurée de -27 px),
# et (2) les plans biaisés des débuts de vol. Avec le double tampon, une
# preuve fantôme meurt au plus REBUILD_PERIOD pas après sa pose ; les
# faces extraites sont l'union des deux tampons, la couverture ne
# s'effondre jamais pendant la reconstruction.
REBUILD_PERIOD = 400
# Extraction depuis les deux tampons ("deux", couverture maximale) ou
# depuis le seul tampon jeune ("jeune" : preuve récente, cohérente avec la
# fenêtre de correction GPS, mais couverture réduite aux murs vus dans les
# derniers REBUILD_PERIOD pas).
EXTRACTION_TAMPONS = "deux"


def _calibre_faces(faces, px, py, psi, lidar, *,
                   w_min=0.35, n_min=5, porte=15.0, portee=300.0):
    """Recentre chaque face sur le mur tel que vu par l'estimation.

    Ne touche ni au filtre ni à ses portes : c'est une préparation de la
    liste de faces, avant set_faces. Les faces sans assez de rayons
    appariés au pas courant sont laissées telles quelles (mur hors de
    vue : aucune raie ne les sert de toute façon).
    """
    calibrees = []
    for (nx, ny, c, smin, smax) in faces:
        npxy = nx * px + ny * py
        if npxy > c:
            deltas = []
            for (beta, d) in lidar:
                if d is None:
                    continue
                ang = psi + beta
                w = nx * math.cos(ang) + ny * math.sin(ang)
                if w > -w_min:
                    continue
                d_pred = (c - npxy) / w
                if d_pred <= 0.0 or d_pred > portee:
                    continue
                i = d - d_pred
                if -porte <= i <= porte:
                    deltas.append(w * i)
            if len(deltas) >= n_min:
                c = c + float(sum(deltas)) / len(deltas)
        calibrees.append((nx, ny, c, smin, smax))
    return calibrees


def _mediane_ponderee(valeurs, poids):
    """Médiane pondérée : valeur au franchissement de 50 % du poids total.
    Utilisée pour le re-basage des plans : chaque pas y pèse autant que
    les impacts qu'il a écrits dans la grille, comme la carte elle-même."""
    if not valeurs:
        return 0.0
    ordre = np.argsort(np.asarray(valeurs, dtype=float))
    v = np.asarray(valeurs, dtype=float)[ordre]
    w = np.asarray(poids, dtype=float)[ordre]
    c = np.cumsum(w)
    return float(v[int(np.searchsorted(c, 0.5 * c[-1]))])


class MyDroneCircuitCarteEstimee(MyDroneCircuitAR1):
    """MyDroneCircuit + filtre AR(1) ancré sur des faces estimées en vol."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._mappers = [LidarMapper(map_size=MAPPER_TAILLE),
                        LidarMapper(map_size=MAPPER_TAILLE)]
        self.mapper = self._mappers[0]   # tampon le plus mature (diag)
        self._swap_t = None
        self.nb_faces = 0
        self._angles_lidar = None
        # (gps - est) des derniers pas avec GPS, pondéré par le nombre
        # d'impacts lidar écrits dans la grille au même pas : la médiane
        # de re-basage doit estimer le repère de la CARTE, dont les plans
        # sont des médianes de cellules pondérées par leurs détections ;
        # une médiane d'offsets uniforme (un pas = un poids) est biaisée
        # par rapport à cette pondération (les temps d'arrêt écrivent
        # beaucoup d'impacts sur peu de cellules) : écart mesuré ±3-5 px.
        self._offsets_gps = deque()
        self._offset_courant = np.zeros(2)   # dernier différentiel connu
        self._faces_cache = []              # dernières faces extraites
        self._impacts_dernier_pas = 0
        self._serie_sans_gps = 0            # pas consécutifs hors GPS

    # ------------------------------------------------- lecture unique des capteurs

    def _capteurs(self):
        """Lecture UNIQUE des capteurs du pas, numpy-safe.

        Renvoie (gps, compas, odom, lidar_filtre, ranges_mapper,
        angles_mapper) : gps / compas / odom None si coupés ;
        lidar_filtre = [(angle, distance ou None), ...] sur RAY_STEP rayons
        (le filtre applique son seuil de 295 px) ; ranges / angles du mapper
        sur MAPPER_RAY_STEP rayons (le mapper applique son seuil de 275 px).
        """
        gps = None
        g = self.measured_gps_position()
        if g is not None and len(g) == 2:
            gx, gy = float(g[0]), float(g[1])
            if not (np.isnan(gx) or np.isnan(gy)):
                gps = (gx, gy)

        compas = None
        c = self.measured_compass_angle()
        if c is not None:
            c = float(c)
            if not np.isnan(c):
                compas = c

        odom = None
        o = self.odometer_values()
        if o is not None and len(o) == 3:
            d, a, th = float(o[0]), float(o[1]), float(o[2])
            if not (np.isnan(d) or np.isnan(a) or np.isnan(th)):
                odom = (d, a, th)

        lidar = None
        ranges_mapper = None
        angles_mapper = None
        vals = self.lidar_values()
        if vals is not None and len(vals) != 0:
            if self._angles_lidar is None:
                self._angles_lidar = np.asarray(self.lidar_rays_angles(),
                                                dtype=float)
            angles = self._angles_lidar
            lidar = []
            for i in range(0, len(vals), RAY_STEP):
                v = float(vals[i])
                lidar.append((float(angles[i]),
                              None if np.isnan(v) else v))
            ranges_mapper = np.asarray(vals, dtype=float)[::MAPPER_RAY_STEP]
            angles_mapper = angles[::MAPPER_RAY_STEP]
        return gps, compas, odom, lidar, ranges_mapper, angles_mapper

    # ------------------------------------------------------------- filtre passif

    def control(self):
        # 1. protocole inchangé (piloté sur la position réelle) : on saute
        #    le control() de MyDroneCircuitAR1, le filtre est avancé ici
        cmd = super(MyDroneCircuitAR1, self).control()
        t0 = time.perf_counter()
        nb_faces = self.nb_faces
        try:
            gps, compas, odom, lidar, ranges_m, angles_m = self._capteurs()
            if gps is None:
                self._serie_sans_gps += 1
            else:
                self._serie_sans_gps = 0
            t = self.elapsed_timestep

            # 3. extraction périodique de faces depuis la carte estimée,
            #    corrigées du décalage de mode commun (cf. ci-dessus)
            if self.filtre.initialise and t > 0 and t % EXTRACTION_PERIOD == 0:
                tamp = (self._mappers if EXTRACTION_TAMPONS == "deux"
                        else self._mappers[1:])
                faces = []
                for m in tamp:
                    faces.extend(extraire_faces(m.occupancy_grid_,
                                                timestep=t,
                                                **dict(EXTRACTION_KWARGS)))
                faces = _fusionne_faces(faces)
                if CALIBRATION_FACES_LIDAR and lidar:
                    px = float(self.filtre.x[self.filtre.IPX])
                    py = float(self.filtre.x[self.filtre.IPY])
                    psi = float(self.filtre.x[self.filtre.IPSI])
                    faces = _calibre_faces(faces, px, py, psi, lidar)
                if CORRECTION_EXTRACTION_GPS and self._offsets_gps:
                    fen = list(self._offsets_gps)[
                        -int(CORRECTION_EXTRACTION_FENETRE):]
                    # poids UNIFORME par pas GPS : la pondération par
                    # impacts (v12, MSE 77) donnait aux pas de dwell et de
                    # visibilité murale (84 impacts) le contrôle de la
                    # médiane : ō ≈ b̄(époques visibles) - ē(époques
                    # visibles) ≈ 0, la rebase était neutralisée. Uniforme,
                    # ō est la médiane de b(t) sur les pas GPS du run : b
                    # est zéro-moyen, ō ≈ -ē run ≈ l'opposé de la jauge
                    # moyenne des faces, la rebase annule la jauge commune.
                    ox = CORRECTION_EXTRACTION_GAIN * _mediane_ponderee(
                        [d[0] for d in fen], [1.0] * len(fen))
                    oy = CORRECTION_EXTRACTION_GAIN * _mediane_ponderee(
                        [d[1] for d in fen], [1.0] * len(fen))
                    faces = [(nx, ny,
                              c + nx * ox + ny * oy,
                              smin + abs(ny) * ox + abs(nx) * oy,
                              smax + abs(ny) * ox + abs(nx) * oy)
                             for (nx, ny, c, smin, smax) in faces]
                self._faces_cache = faces
                self.nb_faces = len(faces)
                nb_faces = len(faces)

            # 4. filtre passif D'ABORD : mesures du pas écoulé + commande
            #    du pas précédent, ancré sur les faces courantes. Le filtre
            #    produit ainsi l'estimation du pas courant AVANT la mise à
            #    jour de la carte : le lidar a été mesuré depuis la pose du
            #    pas courant, la carte doit être reconstruite depuis
            #    l'estimation de CE pas (l'estimation du pas précédent,
            #    essayée en premier, décale chaque impact de toute la
            #    distance parcourue au pas précédent : ~12 px dans le sens
            #    du mouvement, nappe systématiquement décalée).
            if FACES_SEULEMENT_SANS_GPS:
                # le filtre ne voit les faces que lorsque le GPS est
                # absent : hors zone, GPS+odomètre+compas seuls (le
                # plancher mesuré), en zone, la carte tient l'estimation.
                self.filtre.set_faces(
                    self._faces_cache if (gps is None and lidar)
                    else [])
            else:
                # variante de diagnostic : faces engagées aussi hors zone
                self.filtre.set_faces(
                    self._faces_cache if lidar else [])
            est = self.filtre.step(gps=gps, compas=compas, odom=odom,
                                  lidar=lidar, cmd=self._cmd_prec)
            ex, ey = est if est is not None else (None, None)
            n_imp = 0
            if gps is not None and ex is not None:
                self._offsets_gps.append(
                    (gps[0] - ex, gps[1] - ey, max(1, self._impacts_dernier_pas)))
                if CORRECTION_INSERTION_GPS:
                    # v9 : offset d'insertion = o = gps - est, valeur par
                    # valeur. L'impact écrit = impact_est + o = MUR VRAI +
                    # b(t) : la correction ne dépend NI de b̂ NI de
                    # l'erreur d'estimation. Avec la mémoire longue de
                    # l'extraction (tau infini), la médiane de bande
                    # moyenne b sur tout l'historique d'écriture : le plan
                    # extrait ~ mur + médiane(b) ~ mur (b est un processus
                    # AR(1) zéro-moyen, sigma 5 px, tau 50 pas).
                    # Échecs mesurés des variantes :
                    #  - o - b̂ (v8, MSE 133) : b̂ ne se sépare de e que par
                    #    l'odomètre sans faces (des centaines de pas) ; la
                    #    carte cimente l'erreur b - b̂ de l'époque de
                    #    naissance, puis les rayons auto-cohérents la
                    #    défendent (deadlock : b̂ figé, carte figée) ;
                    #  - calibration des faces sur l'estimation (v7, MSE
                    #    117) : les faces coïncident avec l'estimation, 46
                    #    rayons par pas valident l'état, la covariance
                    #    s'effondre, le GPS est minoritaire : l'erreur
                    #    initiale est figée et se cache dans b̂ ;
                    #  - passe-haut (repère figé à la naissance, MSE 67).
                    # Sans GPS ce pas : on garde le dernier offset connu
                    # (b varie lentement, e est tenu par la carte).
                    self._offset_courant = np.asarray(
                        (gps[0] - ex, gps[1] - ey), dtype=float)

            # 5. mise à jour des DEUX grilles par l'estimation COURANTE
            #    du filtre, alignée sur le pas des mesures (variante de
            #    diagnostic : par le GPS brut), permutation périodique
            if (self.filtre.initialise and ranges_m is not None
                    and t >= MAPPER_DEBUT
                    and (gps is not None
                         or (not MAPPER_GEL_EN_ZONE
                             and self._serie_sans_gps > VAGUE_RETARD))):
                # Mapper GELÉ en zone sans GPS (v15) : l'offset
                # d'insertion y est périmé (pas de GPS pour le rafraîchir),
                # écrire « est + offset gelé » fait suivre la carte à la
                # dérive de l'estimation, l'extraction relit ces cellules
                # et la boucle dérive librement (mesuré : e ±25-30 en
                # zone, MSE carte 5 = 892 vs 69 GPS brut). La carte reste
                # donc sur ses preuves d'avant-zone : les faces tiennent
                # l'estimation, qui ne peut plus dériver.
                if self._swap_t is None:
                    self._swap_t = t
                elif (t - self._swap_t) % REBUILD_PERIOD == 0 \
                        and t != self._swap_t:
                    # le tampon jeune entre en maturité, le vieux repart
                    # de zéro : les preuves obsolètes et fantômes meurent
                    self._mappers.reverse()
                    self.mapper = self._mappers[0]
                    self._mappers[1].occupancy_grid_ = type(
                        self._mappers[1].occupancy_grid_)(
                        *self._mappers[1].map_size_)
                if MAPPER_SUR_GPS_BRUT:
                    if gps is not None and self.filtre.initialise:
                        psi = float(self.filtre.x[self.filtre.IPSI])
                        for m in self._mappers:
                            m.update_occupancy_grid(
                                np.asarray(gps, dtype=float), psi,
                                ranges_m, angles_m, t)
                else:
                    px = float(self.filtre.x[self.filtre.IPX])
                    py = float(self.filtre.x[self.filtre.IPY])
                    psi = float(self.filtre.x[self.filtre.IPSI])
                    pose = np.asarray((px, py), dtype=float)
                    offs = (self._offset_courant
                            if CORRECTION_INSERTION_GPS else None)
                    self._impacts_dernier_pas = 0
                    for m in self._mappers:
                        n = m.update_occupancy_grid(
                            pose, psi, ranges_m, angles_m, t,
                            offset_monde=offs)
                        if n:
                            self._impacts_dernier_pas = n
            gx, gy = gps if gps is not None else (None, None)
            tp = self._vraie_position()
            tx, ty = tp if tp is not None else (None, None)
            self.journal_filtre.append((t, ex, ey, gx, gy, tx, ty,
                                        nb_faces,
                                        (time.perf_counter() - t0) * 1000.0))
        except Exception:
            # la trajectoire ne doit JAMAIS dépendre du filtre ni du mapper :
            # ligne vide (alignement préservé) et vol inchangé
            self.journal_filtre.append((self.elapsed_timestep,
                                        None, None, None, None, None, None,
                                        nb_faces,
                                        (time.perf_counter() - t0) * 1000.0))
        # commande courante, normalisée comme _apply_commands, pour le
        # pas suivant
        try:
            self._cmd_prec = self._normalise_cmd(cmd["forward"],
                                                 cmd["lateral"])
        except Exception:
            self._cmd_prec = (0.0, 0.0)
        return cmd

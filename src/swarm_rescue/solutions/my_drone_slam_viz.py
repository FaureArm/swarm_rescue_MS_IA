"""
Drone d'illustration du SLAM (REPERE_DRONE_SLAM_VIZ).

MyDroneSlamViz hérite de MyDroneCircuitCarteEstimee et n'ajoute AUCUNE
logique de vol : control() appelle d'abord celui du parent (protocole,
capteurs, filtre, mapper, extraction de faces, journalisation :
strictement inchangés), puis prélève toutes les VIZ_PERIOD pas un
instantané de la carte en construction :

- cellules OCCUPIED des DEUX tampons du mapper (coordonnées monde) :
  les impacts lidar reconstruits, c'est-à-dire la carte au sens strict ;
- cellules FREE sous-échantillonnées (plafond VIZ_MAX_CELLULES_LIBRES) :
  l'espace balayé par les rayons, pour voir la couverture progresser ;
- faces extraites courantes (copie de _faces_cache du parent) : les
  segments (nx, ny, c, smin, smax) servis au filtre, rafraîchis toutes
  les EXTRACTION_PERIOD pas par le parent ;
- poses du pas (estimation, GPS, position réelle), lues dans la
  dernière ligne de journal_filtre : le journal du parent reste la
  seule écriture, il n'y a aucune relecture de capteur ici ;
- cap estimé psi (état du filtre), pour orienter le marqueur.

Les instantanés vont dans self.instantanes (liste, pour la relecture
animée après le vol) et, si un rendu est installé (variable de module
RENDU, posée par le notebook AVANT le lancement de la carte), sont
transmis en direct : le notebook affiche la carte PENDANT que la
simulation tourne.

La visualisation ne doit JAMAIS retoucher au vol : tout l'instantané
est dans un try/except à écrasement silencieux (une erreur d'affichage
ne change ni la trajectoire, ni le filtre, ni le journal, déjà écrit
par le parent à ce stade).
"""

import numpy as np

from swarm_rescue.solutions.my_drone_circuit_carte_estimee import (
    MyDroneCircuitCarteEstimee)

REPERE_DRONE_SLAM_VIZ = "slam_viz_instantanes_v1"

# Réglages posés par configurer_drone() avant la construction de la carte.
VIZ_PERIOD = 30                  # un instantané toutes les VIZ_PERIOD pas
VIZ_MAX_CELLULES_LIBRES = 24000  # plafond de cellules FREE par instantané

# Rendu en direct : fonction (drone, instantané) appelée depuis control(),
# ou None (aucune interaction avec le simulateur). Posé par le notebook.
RENDU = None


def cellules_etat(mapper, etat, plafond=None):
    """Cellules monde d'un état (OCCUPIED / FREE) de la grille du mapper.

    plafond : si le nombre dépasse, la liste est sous-échantillonnée
    régulièrement (ordre de np.nonzero = balayage par lignes) : le dessin
    reste léger, la forme de la nappe est préservée.
    """
    grid = mapper.occupancy_grid_
    states = grid.classify_cells()
    gx, gy = np.nonzero(states == etat)
    if plafond is not None and len(gx) > plafond:
        pas = int(np.ceil(len(gx) / float(plafond)))
        gx, gy = gx[::pas], gy[::pas]
    return ((gx - grid.width // 2).astype(np.int16),
            (gy - grid.height // 2).astype(np.int16))


class MyDroneSlamViz(MyDroneCircuitCarteEstimee):
    """MyDroneCircuitCarteEstimee + instantanés périodiques de la carte."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.instantanes = []

    def _instantane(self, t):
        """Prélève un instantané de la carte et des poses du pas.

        Retourne None si le journal n'a pas encore de ligne (rien à
        montrer). Ne lit JAMAIS les capteurs (lecture unique du parent).
        """
        if not self.journal_filtre:
            return None
        pas, ex, ey, gx, gy, tx, ty, nb_faces, _cout = (
            tuple(self.journal_filtre[-1]) + (None, None))[:9]
        psi = None
        if getattr(self.filtre, "initialise", False):
            try:
                psi = float(self.filtre.x[self.filtre.IPSI])
            except Exception:
                psi = None
        occ_x, occ_y, lib_x, lib_y = [], [], [], []
        plafond_lib = None
        if VIZ_MAX_CELLULES_LIBRES:
            plafond_lib = max(1, VIZ_MAX_CELLULES_LIBRES
                              // max(1, len(self._mappers)))
        for m in self._mappers:
            ox, oy = cellules_etat(m, m.occupancy_grid_.OCCUPIED, 16000)
            occ_x.append(ox)
            occ_y.append(oy)
            lx, ly = cellules_etat(m, m.occupancy_grid_.FREE, plafond_lib)
            lib_x.append(lx)
            lib_y.append(ly)
        return {
            "t": int(pas) if pas is not None else int(t),
            "ex": ex, "ey": ey, "psi": psi,
            "gx": gx, "gy": gy, "tx": tx, "ty": ty,
            "nb_faces": int(nb_faces) if nb_faces is not None else 0,
            "occ_x": np.concatenate(occ_x),
            "occ_y": np.concatenate(occ_y),
            "libre_x": np.concatenate(lib_x),
            "libre_y": np.concatenate(lib_y),
            "faces": [tuple(f) for f in self._faces_cache],
        }

    def control(self):
        cmd = super().control()
        try:
            if VIZ_PERIOD > 0 and self.elapsed_timestep % VIZ_PERIOD == 0:
                snap = self._instantane(self.elapsed_timestep)
                if snap is not None:
                    self.instantanes.append(snap)
                    rendu = RENDU
                    if rendu is not None:
                        rendu(self, snap)
        except Exception:
            pass   # l'illustration ne doit jamais casser le vol
        return cmd

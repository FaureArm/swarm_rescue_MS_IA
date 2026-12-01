"""
Wrapper « débruiteur AR(1) » du protocole 6 cartes (REPERE_WRAPPER_AR1_6_CARTES).

MyDroneCircuitAR1 hérite de MyDroneCircuit : le protocole (détection des
checkpoints sur la position réelle, arrêts du tour 1, enchaînement des tours)
est STRICTEMENT IDENTIQUE, donc la trajectoire ne change pas. La seule
différence : chaque appel à control() alimente en plus le filtre à biais
d'état AR(1) (debruiteur_ar1.FiltreBiaisAR1) avec les capteurs du pas
écoulé et la commande du pas précédent, et journalise l'estimation.

Le filtre est PASSIF : il n'influence jamais la commande. Aucune exception
ne sort de control() : en cas d'imprévu, l'estimation du pas vaut None dans
le journal et le vol continue à l'identique.

Ordre exact d'un pas (celui du simulateur réel) :

1. super().control() renvoie la commande courante u_t (protocole piloté
   sur la position réelle, inchangé) ;
2. le filtre prédit l'état courant à partir de l'état du pas précédent,
   de la mesure odométrique du pas écoulé et de la commande u_{t-1} du pas
   PRÉCÉDENT, puis se corrige avec le GPS, le compas et le lidar mesurés
   à l'instant courant ;
3. la commande u_t est normalisée exactement comme DroneBase
   ._apply_commands (clamp [-1, 1] par axe, puis norme (forward, lateral)
   > 1 -> division par la norme) et mémorisée pour le pas suivant.

Journal : journal_filtre, une ligne par appel à control(), alignée ligne à
ligne avec drone.log : (t, ex, ey, gx, gy, tx, ty) où (ex, ey) est
l'estimation du filtre (None avant le premier ping GPS), (gx, gy) le GPS
brut (None dans une zone sans GPS), (tx, ty) la position réelle (None si
le garde-fou du simulateur interdit de la lire).

La configuration (faces lidar des murs connus, paramètres du filtre) est
posée par configurer_filtre("carte_N") AVANT la construction de la carte :
le drone est instancié dans le __init__ de la carte et lit
FILTRE_FACES / FILTRE_KWARGS de son module au moment de sa construction.
"""

import math

import numpy as np

from swarm_rescue.simulation.utils.true_state_guard import true_state_is_allowed
from swarm_rescue.solutions.my_drone_circuit import MyDroneCircuit
from swarm_rescue.solutions.debruiteur_ar1 import FiltreBiaisAR1

# posés par configurer_filtre() avant la construction de la carte
FILTRE_FACES = []
FILTRE_KWARGS = {}

RAY_STEP = 4   # un rayon lidar sur quatre alimente le filtre (46 rayons)


class MyDroneCircuitAR1(MyDroneCircuit):
    """MyDroneCircuit + filtre passif à biais d'état AR(1) (journal seul)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.filtre = FiltreBiaisAR1(faces_murs=list(FILTRE_FACES),
                                     **dict(FILTRE_KWARGS))
        self.journal_filtre = []
        self._cmd_prec = (0.0, 0.0)

    # ----------------------------------------------------- filtre passif

    @staticmethod
    def _normalise_cmd(forward, lateral):
        """Exactement DroneBase._apply_commands : clamp par axe puis norme.

        La rotation n'entre PAS dans la norme (c'est la règle du
        simulateur) : seul le couple (forward, lateral) est normalisé.
        """
        cf = max(min(float(forward), 1.0), -1.0)
        cl = max(min(float(lateral), 1.0), -1.0)
        n2 = cf * cf + cl * cl
        if n2 > 1.0:
            n = math.sqrt(n2)
            cf, cl = cf / n, cl / n
        return (cf, cl)

    def _capteurs_pour_filtre(self):
        """Extraction numpy-safe des mesures du pas courant.

        Renvoie (gps, compas, odom, lidar) : None pour un capteur coupé
        (zone sans GPS) ; lidar = [(angle_rayon, distance ou None), ...]
        sur RAY_STEP rayons, dans l'ordre de lidar_rays_angles().
        """
        gps = None
        g = self.measured_gps_position()
        if g is not None and len(g) == 2:
            gx, gy = float(g[0]), float(g[1])
            if not (math.isnan(gx) or math.isnan(gy)):
                gps = (gx, gy)

        compas = None
        c = self.measured_compass_angle()
        if c is not None:
            c = float(c)
            if not math.isnan(c):
                compas = c

        odom = None
        o = self.odometer_values()
        if o is not None and len(o) == 3:
            d, a, th = float(o[0]), float(o[1]), float(o[2])
            if not (math.isnan(d) or math.isnan(a) or math.isnan(th)):
                odom = (d, a, th)

        lidar = None
        vals = self.lidar_values()
        if vals is not None and len(vals) != 0:
            angles = self.lidar_rays_angles()
            lidar = []
            for i in range(0, len(vals), RAY_STEP):
                v = float(vals[i])
                lidar.append((float(angles[i]),
                              None if math.isnan(v) else v))
        return gps, compas, odom, lidar

    def _vraie_position(self):
        """Position réelle si le garde-fou l'autorise, sinon None.

        Le garde (SWARM_RESCUE_ALLOW_TRUE_STATE) est posé par la cellule
        d'imports du notebook : sans lui, true_position() lève depuis
        control() et le journal n'a simplement pas de colonne « vrai ».
        """
        try:
            if not true_state_is_allowed():
                return None
            p = self.true_position()
            if p is None or len(p) < 2:
                return None
            tx, ty = float(p[0]), float(p[1])
            if math.isnan(tx) or math.isnan(ty):
                return None
            return (tx, ty)
        except Exception:
            return None

    def control(self):
        # 1. protocole inchangé (piloté sur la position réelle)
        cmd = super().control()
        # 2. filtre passif : mesures du pas écoulé + commande du pas précédent
        try:
            gps, compas, odom, lidar = self._capteurs_pour_filtre()
            est = self.filtre.step(gps=gps, compas=compas, odom=odom,
                                   lidar=lidar, cmd=self._cmd_prec)
            ex, ey = est if est is not None else (None, None)
            gx, gy = gps if gps is not None else (None, None)
            tp = self._vraie_position()
            tx, ty = tp if tp is not None else (None, None)
            self.journal_filtre.append((self.elapsed_timestep,
                                        ex, ey, gx, gy, tx, ty))
        except Exception:
            # la trajectoire ne doit JAMAIS dépendre du filtre : on journalise
            # une ligne vide (alignement préservé avec drone.log) et on continue
            self.journal_filtre.append((self.elapsed_timestep,
                                        None, None, None, None, None, None))
        # 3. commande courante, normalisée comme _apply_commands, pour le
        #    pas suivant
        try:
            self._cmd_prec = self._normalise_cmd(cmd["forward"],
                                                 cmd["lateral"])
        except Exception:
            self._cmd_prec = (0.0, 0.0)
        return cmd

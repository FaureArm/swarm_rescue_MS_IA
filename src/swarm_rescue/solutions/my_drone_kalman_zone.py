"""
MyDroneKalmanZone : superpose TROIS filtres de Kalman au drone d'experience
MyDroneZoneWaypoints (waypoints + zones carrees), sans toucher a sa loi
de commande. v2 : support du blackout GPS (zone sans GPS).

Objectif : comparer, sur la meme trajectoire et les memes mesures :
  1. le KF "basique" du TP : etat [x, y, vx, vy], bruit de mesure suppose
     blanc (ce qui est FAUX ici, c'est le but de la comparaison) ;
  2. le KF a "etat augmente" pour bruit AR(1) : etat [x, y, vx, vy, bx, by],
     le biais GPS est estime comme un etat (methode Bryson-Henrikson) ;
  3. le KF "fusion" : le KF augmente + la mesure de vitesse de l'odometre.
     La vitesse odometre est un bruit BLANC, independant du biais GPS :
     elle rend la vitesse directement observable.

v2 blackout GPS (NoGpsZone) : dans la zone le GPS, le compas et
measured_velocity() renvoient None, mais l'odometre (dist, angle relatif,
rotation) reste ACTIF. Les filtres passent alors en :
  - prediction seule (KF basique, KF augmente) ;
  - prediction + correction de VITESSE seule (KF fusion), la vitesse etant
    reconstruite depuis l'odometre et le cap integre du harness :
    v = dist * (cos(yaw_integre + alpha), sin(yaw_integre + alpha)).
Le harness vole dans ce cas sur position_estimate_ / velocity_estimate_
(deposes ici chaque pas) : c'est le comportement du debruiteur en
odomtrie seule, le point central du protocole carte 3.

Le journal (hist_*) enregistre maintenant CHAQUE pas des l'init du filtre
fusion, avec NaN pour les pings GPS absents et deux colonnes nouvelles :
hist_blackout (1 si pas de GPS ce pas) et hist_state (0 = tour fly,
1 = tour stop en vol, 2 = freinage en zone).

Bruits du simulateur (cf. drone_sensors.py) :
    GPS   : AR(1), e_t = 0.98 e_{t-1} + w_t, std stationnaire 5 px/axe ;
    compas : AR(1), std 4 deg ;
    odometre : blanc, 0.2 px sur la distance, 8 deg sur l'angle du
               deplacement, 1 deg sur la rotation.
La vitesse mesuree (odometre + compas) cumule ces bruits : l'erreur de
DIRECTION domine (~0.156 rad RMS), PROPORTIONNELLE a la vitesse. Le filtre
fusion utilise en consequence un sigma_v ADAPTATIF recalcule a chaque pas.

draw_top_layer() affiche en direct, a chaque dt :
    croix rouge   = ping GPS bruite (+ trait vers la position reelle)
    croix orange  = estimation KF basique (+ trait)
    croix bleue   = estimation KF augmente (+ trait)
    croix verte   = estimation KF fusion GPS + odometre (+ trait)
En blackout, la croix verte continue seule (prediction + odometre).

Position vraie : interdite dans control() par le garde-fou du simulateur.
Le notebook desactive le garde-fou via SWARM_RESCUE_ALLOW_TRUE_STATE=1,
prevu pour le simulateur pour le debug/logging.
"""

import atexit

import arcade
import numpy as np

from swarm_rescue.solutions.my_drone_zone_waypoints import MyDroneZoneWaypoints

try:
    # Le garde-fou du simulateur (voir true_state_guard.py)
    from swarm_rescue.simulation.drone.drone_abstract import TrueStateAccessError
except ImportError:  # anciennes versions du simulateur
    TrueStateAccessError = RuntimeError


# =====================================================================
# Filtre 1 : Kalman "basique" du TP
# =====================================================================
class _KalmanBasic:
    """
    Etat [x, y, vx, vy], vitesse constante, bruit de mesure suppose blanc.
    Vitesses en px/pas (dt = 1 pas de simulation).
    """

    SIGMA_GPS = 5.0     # ecart-type du bruit GPS (px), cf. drone_sensors.py
    SIGMA_ACCEL = 0.5   # bruit d'acceleration du modele (px/pas^2) : a regler

    def __init__(self):
        dt = 1.0
        # transition : position += vitesse * dt
        self.F = np.eye(4)
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        # bruit de modele via l'acceleration
        G = np.zeros((4, 2))
        G[0, 0] = 0.5 * dt * dt
        G[2, 0] = dt
        G[1, 1] = 0.5 * dt * dt
        G[3, 1] = dt
        self.Q = self.SIGMA_ACCEL ** 2 * (G @ G.T)
        # observation de la position
        self.H = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0, 0.0]])
        self.R = self.SIGMA_GPS ** 2 * np.eye(2)
        self.I4 = np.eye(4)
        # covariance initiale
        self.P = np.diag([self.SIGMA_GPS ** 2, self.SIGMA_GPS ** 2, 4.0, 4.0])
        self.x = None
        self.pos = None

    def _predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def step(self, z):
        """Un pas. z = ping GPS [x, y], ou None (blackout : prediction seule)."""
        if z is None:
            if self.x is None:
                return None          # jamais encore vu de GPS
            self._predict()          # dead reckoning a vitesse constante
            self.pos = np.array([self.x[0], self.x[1]])
            return self.pos
        if self.x is None:
            # premier ping : position mesuree, vitesse nulle
            self.x = np.array([z[0], z[1], 0.0, 0.0], dtype=float)
        else:
            self._predict()
            # correction
            innovation = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ innovation
            self.P = (self.I4 - K @ self.H) @ self.P
        self.pos = np.array([self.x[0], self.x[1]])
        return self.pos


# =====================================================================
# Filtre 2 et 3 : Kalman a etat augmente pour bruit AR(1)
# =====================================================================
class _KalmanAR1:
    """
    Etat [x, y, vx, vy, bx, by] : on estime le biais GPS comme un etat.

    Modele du biais (AR(1), cf. utils_noise.py / drone_sensors.py) :
        b_t = PHI * b_{t-1} + w_t, avec w blanc,
        std(w) = SIGMA_GPS * sqrt(1 - PHI^2)   (~1 px ici)

    Mesure GPS : z = position + biais, d'ou H = [I2, 0, I2] et R quasi nul.
    L'estimation de la position reelle est la partie [x, y] de l'etat :
    le filtre a "retranche" le biais tout seul.
    """

    _DIM = 6
    PHI = 0.98           # parametre AR(1) du GPS du simulateur
    SIGMA_GPS = 5.0      # std stationnaire du bruit GPS (px)
    SIGMA_ACCEL = 4.0    # accel reelle jusqu'a ~6 px/pas^2 (F=300, m=50)

    def __init__(self):
        dt = 1.0
        self.sigma_b = self.SIGMA_GPS * np.sqrt(1.0 - self.PHI ** 2)  # ~1 px
        # transition : position/vitesse comme avant, biais en AR(1)
        self.F = np.eye(6)
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        self.F[4, 4] = self.PHI
        self.F[5, 5] = self.PHI
        # bruit de modele : acceleration sur (x, y) + bruit blanc du biais
        G = np.zeros((6, 4))
        G[0, 0] = 0.5 * dt * dt
        G[2, 0] = dt
        G[1, 1] = 0.5 * dt * dt
        G[3, 1] = dt
        G[4, 2] = 1.0
        G[5, 3] = 1.0
        gains = np.array([self.SIGMA_ACCEL, self.SIGMA_ACCEL,
                          self.sigma_b, self.sigma_b])
        self.Q = G @ np.diag(gains ** 2) @ G.T
        # observation GPS : z = position + biais
        self.H = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                           [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        self.R = (0.2 ** 2) * np.eye(2)   # mesure GPS quasi sans bruit
        self.I6 = np.eye(6)
        # covariance initiale : biais suppose d'ordre de grandeur sigma_gps
        self.P = np.diag([self.SIGMA_GPS ** 2, self.SIGMA_GPS ** 2,
                          4.0, 4.0,
                          self.SIGMA_GPS ** 2, self.SIGMA_GPS ** 2])
        self.x = None
        self.pos = None

    # -- briques reutilisees par le filtre de fusion --------------------
    def _init_state(self, z, v_meas=None):
        self.x = np.array([z[0], z[1], 0.0, 0.0, 0.0, 0.0], dtype=float)
        if v_meas is not None:
            self.x[2] = v_meas[0]
            self.x[3] = v_meas[1]

    def _predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _correct(self, z, H, R):
        innovation = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (self.I6 - K @ H) @ self.P

    def step(self, z, v_meas=None):
        """Un pas. z = ping GPS ou None ; v_meas ignore (GPS seul ici).

        z = None (blackout) : prediction seule apres init.
        """
        if self.x is None:
            if z is None:
                return None              # jamais encore vu de GPS
            self._init_state(z)
            self.pos = np.array([self.x[0], self.x[1]])
            return self.pos
        self._predict()
        if z is not None:
            self._correct(z, self.H, self.R)
        # blackout GPS : ce filtre n'a pas d'autre mesure, prediction seule
        self.pos = np.array([self.x[0], self.x[1]])
        return self.pos


class _KalmanFusion(_KalmanAR1):
    """
    Filtre 3 : KF augmente + mesure de vitesse odometre.

    La vitesse mesuree (odometre + compas) observe directement [vx, vy],
    independamment du biais GPS. Mais son bruit depend de la vitesse :
    la distance odometre est un BLANC excellent (0.2 px/pas), alors que la
    DIRECTION cumule l'angle odometer (8 deg, blanc) et le compas (4 deg,
    AR(1)) : l'erreur laterale vaut ~KANG * |v| px/pas. D'ou la variance
    adaptative recalculee a chaque pas :

        sigma_v^2 = SIGMA_VEL_MIN^2 + (KANG * |v_mes|)^2

    Les deux mesures restent empilees en une seule correction :
        z = [gps_x, gps_y, v_meas_x, v_meas_y]
        H = [ I2 0 I2 ]   (z_gps = position + biais)
            [ 0  I2 0  ]   (z_vel = vitesse)

    Blackout GPS (v2) : si z est None mais v_meas disponible (vitesse
    reconstruite depuis l'odometre et le cap integre par le harness), le
    filtre fait la correction de vitesse SEULE. Si les deux manquent,
    prediction seule. Si l'odometre est indisponible, correction GPS seule.
    """

    SIGMA_VEL_MIN = 0.2   # bruit blanc de la distance odometre (px/pas)
    KANG = 0.156          # erreur de direction RMS en rad : 8deg + 4deg compas

    def __init__(self):
        super().__init__()
        # mesures empilees : [GPS ; vitesse odometre] (H fixe, R variable)
        self.Hf = np.vstack([self.H,
                             np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                                       [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])])
        # observation de la vitesse seule (blackout)
        self.Hv = self.Hf[2:4]

    def _sigma_vel2(self, v_meas):
        vmag = float(np.hypot(v_meas[0], v_meas[1]))
        return self.SIGMA_VEL_MIN ** 2 + (self.KANG * vmag) ** 2

    def step(self, z, v_meas=None):
        if self.x is None:
            if z is None:
                return None              # jamais encore vu de GPS
            self._init_state(z, v_meas)
            self.pos = np.array([self.x[0], self.x[1]])
            return self.pos
        self._predict()
        if z is not None and v_meas is not None:
            # correction jointe GPS + vitesse
            Rf = np.diag([0.04, 0.04, self._sigma_vel2(v_meas),
                          self._sigma_vel2(v_meas)])
            self._correct(np.array([z[0], z[1], v_meas[0], v_meas[1]]),
                          self.Hf, Rf)
        elif z is not None:
            # odometre indisponible : GPS seul (degrade, sans crash)
            self._correct(z, self.H, self.R)
        elif v_meas is not None:
            # blackout GPS : correction de vitesse odometrique seule
            self._correct(np.asarray(v_meas, dtype=float),
                          self.Hv, self._sigma_vel2(v_meas) * np.eye(2))
        # sinon : plus aucune mesure, prediction seule
        self.pos = np.array([self.x[0], self.x[1]])
        return self.pos


# =====================================================================
# Drone : commande du harness (waypoints + zones) + filtres observateurs
# =====================================================================
class MyDroneKalmanZone(MyDroneZoneWaypoints):
    """
    Vol MyDroneZoneWaypoints (waypoints, mode stop/fly par tour, plafond
    v_max, repli blackout) + les TROIS filtres de Kalman estimes en
    parallele, observateurs.

    Le registre de classe MyDroneKalmanZone.instances permet au notebook de
    relire l'historique apres la simulation : hist_t, hist_gps, hist_basic,
    hist_aug, hist_fusion, hist_true, hist_wp, hist_speed, hist_blackout,
    hist_state.
    """

    # registre de classe : le notebook lit l'historique apres la simu
    instances = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.kf_basic = _KalmanBasic()
        self.kf_aug = _KalmanAR1()
        self.kf_fusion = _KalmanFusion()
        self.last_gps = None
        self.est_basic = None
        self.est_aug = None
        self.est_fusion = None

        # historique pour le MSE
        self.hist_t = []         # pas de temps
        self.hist_gps = []       # ping GPS bruite (NaN, NaN en blackout)
        self.hist_basic = []     # estimation KF basique
        self.hist_aug = []       # estimation KF augmente
        self.hist_fusion = []    # estimation KF fusion GPS+odometre
        self.hist_true = []      # position vraie
        self.hist_wp = []        # waypoint vise a ce pas
        self.hist_speed = []     # vraie vitesse (px/pas), nan si garde-fou actif
        self.hist_blackout = []  # 1 si pas de ping GPS ce pas
        self.hist_state = []     # 0 = tour fly, 1 = tour stop en vol, 2 = freinage

        MyDroneKalmanZone.instances.append(self)

    def _reconstruct_velocity(self):
        """Vitesse odometrique reconstruite pour le blackout.

        Dans une NoGpsZone, measured_velocity() vaut None (compas
        desactive) mais l'odometre reste actif : (dist, alpha, rotation).
        On reconstruit la vitesse avec le cap INTEGRE du harness
        (self._yaw_dr, remis a jour a chaque pas par update_estimate) :
            v = dist * (cos(yaw_dr + alpha), sin(yaw_dr + alpha))
        """
        odom = self.odometer_values()
        if odom is None or odom[0] is None:
            return None
        dist = float(odom[0])
        alpha = float(odom[1]) if odom[1] is not None else 0.0
        ang = self._yaw_dr + alpha
        return np.array([dist * np.cos(ang), dist * np.sin(ang)])

    def update_filter(self):
        """
        Appele par MyDroneZoneWaypoints.control() a chaque pas, avant la
        commande : les trois filtres consomment les memes mesures que le
        harness (GPS, vitesse mesuree, ou odometre seul en blackout),
        deposent leurs estimations pour le repli du harness, puis on
        journalise pour le MSE.
        """
        # 1) mesures ; NaN -> None ; blackout GPS -> z = None
        z = self.measured_gps_position()
        if z is not None and not np.all(np.isfinite(z)):
            z = None
        vm = self.measured_velocity()
        if vm is not None and not np.all(np.isfinite(vm)):
            vm = None
        # blackout : la vitesse odometrique reconstruite remplace vm
        if vm is None:
            vm = self._reconstruct_velocity()

        # 2) les trois filtres, en parallele, sur les memes mesures
        self.est_basic = self.kf_basic.step(z)
        self.est_aug = self.kf_aug.step(z, vm)
        self.est_fusion = self.kf_fusion.step(z, vm)
        self.last_gps = None if z is None else np.array(z, dtype=float)

        # 3) estimations deposees pour le harness :
        #    hors blackout il vole sur le GPS brut (comparaison equitable) ;
        #    en blackout il vole sur la fusion (odomtrie seule).
        self.position_estimate_ = self.est_fusion
        if self.kf_fusion.x is not None:
            self.velocity_estimate_ = np.array(self.kf_fusion.x[2:4],
                                              dtype=float)
        else:
            self.velocity_estimate_ = None

        # 4) journal pour le MSE : chaque pas des l'init du filtre fusion
        #    (position vraie lisible seulement si le garde-fou est desactive,
        #     cf. SWARM_RESCUE_ALLOW_TRUE_STATE dans le notebook)
        if self.est_fusion is not None:
            try:
                true_pos = self.true_position()
            except TrueStateAccessError:
                true_pos = None
            if true_pos is not None:
                try:
                    tv = self.true_velocity()
                    speed = float(np.hypot(tv[0], tv[1]))   # px/pas
                except TrueStateAccessError:
                    speed = None
                nan2 = [float("nan"), float("nan")]
                self.hist_t.append(self.elapsed_timestep)
                self.hist_gps.append([float(z[0]), float(z[1])]
                                     if z is not None else nan2)
                self.hist_basic.append(self.est_basic.copy()
                                       if self.est_basic is not None else nan2)
                self.hist_aug.append(self.est_aug.copy()
                                      if self.est_aug is not None else nan2)
                self.hist_fusion.append(self.est_fusion.copy())
                self.hist_true.append(np.array(true_pos, dtype=float))
                self.hist_wp.append(self.wp_index)
                self.hist_speed.append(speed if speed is not None
                                       else float("nan"))
                self.hist_blackout.append(0 if z is not None else 1)
                self.hist_state.append(self._mode_code())

    def draw_top_layer(self):
        # zones + waypoints du harness (carre orange, points violets)
        super().draw_top_layer()

        if self.est_basic is None:
            return
        try:
            tr = self.true_position()  # autorise dans le dessin (hors control())
        except TrueStateAccessError:
            tr = None

        def _cross(p, color):
            if p is None:
                return
            arcade.draw_circle_filled(float(p[0]), float(p[1]), 3, color)
            if tr is not None:
                arcade.draw_line(float(p[0]), float(p[1]),
                                 float(tr[0]), float(tr[1]), color, 1)

        # ping GPS bruite : croix rouge (absent en blackout)
        _cross(self.last_gps, (200, 30, 30))
        # estimation KF basique : croix orange
        _cross(self.est_basic, (255, 165, 0))
        # estimation KF augmente : croix bleue
        _cross(self.est_aug, (30, 60, 230))
        # estimation KF fusion GPS + odometre : croix verte
        # (en blackout c'est la seule qui continue : dead reckoning + odomtre)
        _cross(self.est_fusion, (30, 180, 60))


def _dump_history_on_exit():
    """Lancement en terminal : sauvegarde l'historique a la fin du processus."""
    arrays = {}
    for i, drone in enumerate(MyDroneKalmanZone.instances):
        if drone.hist_t:
            arrays[f"t_{i}"] = np.asarray(drone.hist_t, dtype=float)
            arrays[f"gps_{i}"] = np.asarray(drone.hist_gps, dtype=float)
            arrays[f"basic_{i}"] = np.asarray(drone.hist_basic, dtype=float)
            arrays[f"aug_{i}"] = np.asarray(drone.hist_aug, dtype=float)
            arrays[f"fuse_{i}"] = np.asarray(drone.hist_fusion, dtype=float)
            arrays[f"true_{i}"] = np.asarray(drone.hist_true, dtype=float)
            arrays[f"wp_{i}"] = np.asarray(drone.hist_wp, dtype=float)
            arrays[f"speed_{i}"] = np.asarray(drone.hist_speed, dtype=float)
            arrays[f"blackout_{i}"] = np.asarray(drone.hist_blackout, dtype=float)
            arrays[f"state_{i}"] = np.asarray(drone.hist_state, dtype=float)
    if arrays:
        np.savez("kalman_history_zone.npz", **arrays)
        print("Historique Kalman sauvegarde dans kalman_history_zone.npz")


atexit.register(_dump_history_on_exit)

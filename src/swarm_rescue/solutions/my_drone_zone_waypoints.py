"""MyDroneZoneWaypoints : harness d'experience waypoints, v2.

Nouveautes de la v2 (protocole « 3 cartes » pour designer un debruiteur
GPS) :

1. ``lap_modes`` : le mode de CHAQUE tour du circuit.
   - ``"fly"``  : comportement de la v1, passage au waypoint suivant des
     que la position entre dans le carre d'acceptation, sans s'arreter ;
   - ``"stop"`` : le drone doit S'ARRETER dans la zone (freinage actif
     jusqu'a ``stop_speed`` px/pas) avant de repartir vers la zone
     suivante.

2. ``v_max`` : plafond de vitesse de croisiere (px/pas). Prerequis du
   protocole : le drone ne peut pas se deplacer au-dela de ce seuil.
   Deux etages (cf. ``compute_thrust``) : erreur de position bornee a
   v_max * KD / KP (regime d'equilibre du PD plafonne), puis plafond
   dur qui retire la composante du thrust accelerant dans le sens du
   mouvement si la vitesse depasse deja v_max.

3. Blackout GPS (NoGpsZone) : dans une zone sans GPS le GPS, le compas
   ET ``measured_velocity()`` renvoient None. L'odometre reste actif.
   Le harness vole alors sur ``self.position_estimate_`` (depose par
   une sous-classe Kalman via ``update_filter()``) et sur un cap integre
   ``self._yaw_dr`` (remis sur le compas des qu'il revient, incremente
   de la rotation odometre sinon).

Le reste est inchange par rapport a la v1 : loi PD de
``MyDroneBasicControl``, carre d'acceptation teste sur la position VRAIE
si le garde-fou est desactive (``SWARM_RESCUE_ALLOW_TRUE_STATE=1``,
mecanisme prevu pour le debug, a ne jamais activer en evaluation
officielle), journal par pas, affichage arcade 2.x ET 3.x.

Parametres (nommes, passes par ``drone_kwargs`` de la carte) :
    waypoints      : liste des [x, y] du circuit (defaut : rectangle
                    +/-(600, 270) de l'arene ouverte).
    zone_half_size : demi-cote du carre d'acceptation (defaut 60 px).
    nb_laps        : nombre de tours (defaut 1).
    lap_modes      : liste des modes par tour, "stop" ou "fly"
                    (defaut : tout "fly", i.e. comportement v1).
    v_max          : plafond de vitesse en px/pas (defaut : aucun).
    stop_speed     : vitesse (px/pas) en dessous de laquelle le drone
                    est considere comme arrete (defaut 0.5).
    max_stop_steps : nombre max de pas de freinage avant de reprendre
                    (securite, defaut 200).
    dwell_steps    : si le drone rase la zone (a moins de 2 fois le
                    demi-cote) sans reussir a y entrer pendant ce nombre
                    de pas, le troncon est considere comme fait et le
                    drone repart (defaut 150). Indispensable en blackout
                    GPS : la derive de l'odometrie seule (~0.14 px par px
                    parcouru) peut faire rater la zone, sans cela le
                    drone resterait bloque en vol stationnaire sur son
                    estimation.

Attributs publis utiles aux sous-classes / au notebook :
    self.waypoints, self.trajectory, self.wp_index,
    self.state ("FLY" ou "STOPPING"), self.lap_modes,
    self.position_estimate_, self.velocity_estimate_, self._yaw_dr,
    self.journal_* (t, gps, compass, odometer, true, mode).
"""

import arcade
import numpy as np

from swarm_rescue.solutions.my_drone_basic_control import MyDroneBasicControl

try:
    # Le garde-fou du simulateur (voir true_state_guard.py)
    from swarm_rescue.simulation.drone.drone_abstract import TrueStateAccessError
except ImportError:  # anciennes versions du simulateur
    TrueStateAccessError = RuntimeError


class MyDroneZoneWaypoints(MyDroneBasicControl):
    """
    Vol de waypoint en waypoint, avec par tour un mode « fly » (sans
    arrêt, comportement v1) ou « stop » (arrêt complet dans chaque zone
    avant de repartir). La loi PD vient de MyDroneBasicControl, seule la
    gestion du but et du plafond de vitesse changent.
    """

    DEFAULT_WAYPOINTS = [(-600.0, -270.0), (600.0, -270.0),
                         (600.0, 270.0), (-600.0, 270.0)]
    DEFAULT_ZONE_HALF_SIZE = 60.0
    DEFAULT_NB_LAPS = 1

    def __init__(self, *, waypoints=None,
                 zone_half_size=DEFAULT_ZONE_HALF_SIZE,
                 nb_laps=DEFAULT_NB_LAPS,
                 lap_modes=None,
                 v_max=None,
                 stop_speed=0.5,
                 max_stop_steps=200,
                 dwell_steps=150,
                 **kwargs):
        super().__init__(**kwargs)

        wps = self.DEFAULT_WAYPOINTS if waypoints is None else waypoints
        self.waypoints = [np.asarray(w, dtype=float) for w in wps]
        self.zone_half_size = float(zone_half_size)
        self.nb_laps = int(nb_laps)

        # mode de chaque tour : "stop" (arret en zone) ou "fly" (v1).
        # Defaut : tout "fly" -> comportement STRICTEMENT identique a v1.
        if lap_modes is None:
            self.lap_modes = ["fly"] * self.nb_laps
        else:
            self.lap_modes = [str(m).lower() for m in lap_modes]
        while len(self.lap_modes) < self.nb_laps:
            self.lap_modes.append(self.lap_modes[-1])

        # prerequis : plafond de vitesse (None = pas de plafond)
        self.v_max = None if v_max is None else float(v_max)

        # parametres de l'arret en zone
        self.stop_speed = float(stop_speed)
        self.max_stop_steps = int(max_stop_steps)
        # reprise sur sejour prolonge pres de la zone (cf. dwell_steps)
        self.dwell_steps = int(dwell_steps)
        self._near_steps = 0
        self.dwell_advances = 0   # nb de troncons "passes" par sejour prolonge

        # trajectoire aplatie : les waypoints repetes nb_laps fois
        self.trajectory = [wp.copy()
                           for _ in range(self.nb_laps)
                           for wp in self.waypoints]
        self.wp_index = 0  # indice du waypoint VISE dans self.trajectory

        # etat de l'arret en zone : "FLY" ou "STOPPING" (freinage actif)
        self.state = "FLY"
        self._stop_steps = 0

        # plafond de vitesse : norme de la poussee reellement appliquee au
        # pas precedent (apres clamp a 1), pour borner le retard de la
        # vitesse mesuree (un demi-pas d'acceleration, 6 px/pas^2 max)
        self._last_u_norm = 0.0

        # point d'extension : estimations d'une sous-classe (ex. Kalman)
        self.position_estimate_ = None
        self.velocity_estimate_ = None

        # cap integre (dead reckoning), remis a jour dans update_estimate()
        self._yaw_dr = 0.0

        # journal par pas : noms distincts des hist_* des sous-classes
        self.journal_t = []        # pas de temps
        self.journal_gps = []      # ping GPS bruite [x, y] ou None
        self.journal_compass = []  # cap compas (rad) ou None
        self.journal_odometer = [] # odometre (dist, alpha, rotation) ou None
        self.journal_true = []     # position vraie [x, y] ou None
        self.journal_mode = []     # 0 = tour fly, 1 = tour stop en vol, 2 = freinage

    # ------------------------------------------------------------------ hook
    def update_filter(self):
        """Hook appele au debut de chaque pas, AVANT la commande.

        A surcharger par les sous-classes pour faire tourner des filtres
        (ex. MyDroneKalmanZone) et deposer leurs estimations dans
        self.position_estimate_ / self.velocity_estimate_ (utilises en
        repli si le GPS vient a manquer).
        """

    # ------------------------------------------------- mode du tour courant
    def _lap_mode(self):
        """Mode ("stop" ou "fly") du tour auquel appartient le waypoint vise."""
        lap = min(self.wp_index // len(self.waypoints), self.nb_laps - 1)
        return self.lap_modes[lap]

    def _mode_code(self):
        """Code journalise : 0 = tour fly, 1 = tour stop en vol, 2 = freinage."""
        if self._lap_mode() != "stop":
            return 0
        return 2 if self.state == "STOPPING" else 1

    # ------------------------------------------------- avancement du circuit
    def _position_for_zone_test(self):
        """Position testee pour le carre d'acceptation.

        Position VRAIE si le garde-fou est desactive (variable
        d'environnement SWARM_RESCUE_ALLOW_TRUE_STATE=1, prevu pour le
        debug), sinon ping GPS mesure.
        """
        try:
            return np.asarray(self.true_position(), dtype=float)
        except TrueStateAccessError:
            return self.measured_gps_position()

    def _in_zone(self, pos):
        """Vrai si pos est dans le carre d'acceptation du waypoint vise."""
        wp = self.trajectory[self.wp_index]
        h = self.zone_half_size
        return (abs(float(pos[0]) - float(wp[0])) <= h
                and abs(float(pos[1]) - float(wp[1])) <= h)

    def _current_speed(self):
        """Vitesse courante (px/pas) pour decider de la fin de l'arret.

        Vitesse VRAIE si le garde-fou est desactive, sinon vitesse
        mesuree (odometre + compas), sinon distance odometre du pas.
        Renvoie inf si aucune mesure : on ne considere jamais l'arret
        fini tant qu'on ne sait pas (securite max_stop_steps).
        """
        try:
            tv = self.true_velocity()
            return float(np.hypot(tv[0], tv[1]))
        except TrueStateAccessError:
            pass
        vm = self.measured_velocity()
        if vm is not None:
            return float(np.hypot(vm[0], vm[1]))
        odom = self.odometer_values()
        if odom is not None and odom[0] is not None:
            return float(abs(odom[0]))
        return float("inf")

    def _advance_waypoint(self):
        """Gestion du waypoint vise selon le mode du tour courant.

        Mode "fly"  : comportement v1, on saute tous les waypoints dont
                      le carre d'acceptation contient la position.
        Mode "stop" : on NE saute PAS dans le carre ; on passe en
                      STOPPING (freinage actif). Le waypoint suivant est
                      vise seulement quand le drone est arrete.

        Reprise sur sejour (les deux modes) : si le drone rase la zone
        (a moins de 2 fois le demi-cote) sans y entrer pendant
        ``dwell_steps`` pas, le troncon est considere comme fait. En
        blackout GPS la derive de l'odometrie fait rater la zone ; sans
        cette reprise le drone resterait bloque en vol stationnaire sur
        son estimation.
        """
        # fin d'arret : vitesse sous le seuil, ou freinage trop long
        if self.state == "STOPPING":
            self._stop_steps += 1
            if (self._current_speed() < self.stop_speed
                    or self._stop_steps >= self.max_stop_steps):
                self.wp_index += 1
                self.state = "FLY"
                self._stop_steps = 0
                self._near_steps = 0
            return

        pos = self._position_for_zone_test()
        if pos is None:
            return

        # sejour prolonge pres de la zone sans reussir a y entrer
        wp = self.trajectory[self.wp_index]
        h = self.zone_half_size
        near = (abs(float(pos[0]) - float(wp[0])) <= 2.0 * h
                and abs(float(pos[1]) - float(wp[1])) <= 2.0 * h)
        self._near_steps = self._near_steps + 1 if near else 0
        if self._near_steps >= self.dwell_steps:
            self.wp_index += 1
            self._near_steps = 0
            self.dwell_advances += 1
            return

        if self._lap_mode() == "stop":
            if self._in_zone(pos):
                self.state = "STOPPING"   # on freine, on n'avance pas encore
            return

        # mode "fly" : boucle v1 (saute aussi les zones deja traversees)
        while self.wp_index < len(self.trajectory):
            if self._in_zone(pos):
                self.wp_index += 1
                self._near_steps = 0
            else:
                break

    def uptade_goal(self):
        """Neutralise le tirage aleatoire de but de MyDroneBasicControl
        (nom de methode heritee, orthographe conservee)."""
        return self.wp_index < len(self.trajectory)

    # ----------------------------------------------------------------- capteurs
    def update_estimate(self):
        """Capteurs, avec repli en cas de blackout GPS.

        - position : GPS mesure ; sinon self.position_estimate_ (depose
          par une sous-classe Kalman dans update_filter()) ; sinon echec
          (le drone n'a aucune idee de ou il est : commandes nulles).
        - cap : compas mesure ; sinon cap integre self._yaw_dr, remis sur
          le compas des qu'il est disponible, sinon incremente de la
          rotation de l'odometre (actif meme dans une NoGpsZone).
        - vitesse : vitesse mesuree (odometre + compas) ; sinon
          self.velocity_estimate_ de la sous-classe ; sinon nulle.
        """
        # cap integre : remis sur le compas des qu'il revient
        compass = self.measured_compass_angle()
        if compass is not None:
            self._yaw_dr = float(compass)
        else:
            odom = self.odometer_values()
            if odom is not None and odom[2] is not None:
                self._yaw_dr += float(odom[2])

        gps = self.measured_gps_position()
        if gps is not None:
            self.position_ = np.asarray(gps, dtype=float)
        elif self.position_estimate_ is not None:
            # blackout GPS : on vole sur l'estimation de la sous-classe
            self.position_ = np.asarray(self.position_estimate_, dtype=float)
        else:
            self.position_ = None

        vel = self.measured_velocity()
        if vel is not None:
            self.velocity_ = np.asarray(vel, dtype=float)
        elif self.velocity_estimate_ is not None:
            self.velocity_ = np.asarray(self.velocity_estimate_, dtype=float)
        else:
            self.velocity_ = np.zeros(2)

        self.yaw_ = float(compass) if compass is not None else self._yaw_dr

        return self.position_ is not None

    # ----------------------------------------------------------------- journal
    def _log_step(self):
        """Enregistre, a chaque pas, le ping GPS, le cap compas,
        l'odometre, la position vraie (si le garde-fou est desactive,
        sinon None) et le code de mode du pas."""
        gps = self.measured_gps_position()
        compass = self.measured_compass_angle()
        odom = self.odometer_values()
        try:
            true_pos = self.true_position()
        except TrueStateAccessError:
            true_pos = None
        self.journal_t.append(self.elapsed_timestep)
        self.journal_gps.append(None if gps is None
                                else [float(gps[0]), float(gps[1])])
        self.journal_compass.append(None if compass is None
                                    else float(compass))
        self.journal_odometer.append(None if odom is None
                                     else [float(v) for v in odom[:3]])
        self.journal_true.append(None if true_pos is None
                                 else [float(true_pos[0]), float(true_pos[1])])
        self.journal_mode.append(self._mode_code())

    # ----------------------------------------------------------------- boucle
    def compute_thrust(self):
        """PD de MyDroneBasicControl avec plafond de vitesse v_max.

        Deux etages :
        1. erreur de position bornee a v_max * KD / KP : la vitesse
           d'equilibre du PD, v = (KP/KD) * |erreur|, ne depasse pas
           v_max. C'est le regime de croisiere.
        2. plafond dur au pire cas : la mesure de vitesse traine d'un
           demi-pas d'acceleration et sa direction est bruitee (~8 deg
           odometre + ~4 deg compas) ; on borne la poussee pour que la
           norme de la vitesse ne depasse pas v_max (le freinage et le
           virage restent autorises).
        """
        e = (np.asarray(self.goal, dtype=float)
             - np.asarray(self.position_, dtype=float))
        if self.v_max is not None:
            e_max = self.v_max * self.KD_VELOCITY / self.KP_POSITION
            e_norm = float(np.hypot(e[0], e[1]))
            if e_norm > e_max:
                e = e * (e_max / e_norm)
        ux = self.KP_POSITION * e[0] - self.KD_VELOCITY * self.velocity_[0]
        uy = self.KP_POSITION * e[1] - self.KD_VELOCITY * self.velocity_[1]
        # plafond dur, au PIRE CAS sur la norme :
        # - la mesure de vitesse (deplacement du pas precedent) traine
        #   d'au plus un demi-pas de l'acceleration APPLIQUEE au pas
        #   precedent (accel = 6 px/pas^2 * poussee, poussee <= 1) ;
        #   d'ou la borne : v_actuelle <= |v mesuree| + 3 * |poussee prev| ;
        # - la poussee DANS le sens du mouvement est bornee par le deficit
        #   de vitesse restant (le freinage est toujours autorise) ;
        # - la poussee PERPENDICULAIRE augmente la norme en discret, et le
        #   bruit de DIRECTION de la vitesse mesuree (~8 deg odometre +
        #   ~4 deg compas, pire cas ~17 deg) melange les deux composantes :
        #   budget quadratique au pire cas pour |v prochain| <= v_max.
        if self.v_max is not None:
            v = np.asarray(self.velocity_, dtype=float)
            v_meas = float(np.hypot(v[0], v[1]))
            v_now = v_meas + 3.0 * self._last_u_norm  # borne haute v actuelle
            if v_now > 1e-9 and v_meas > 1e-9:
                v_hat = v / v_meas
                u = np.asarray([ux, uy], dtype=float)
                along = float(u[0] * v_hat[0] + u[1] * v_hat[1])
                u_perp = u - along * v_hat
                # 1) poussee longitudinale bornee par le deficit de vitesse
                along_c = min(along, max(0.0, (self.v_max - v_now) / 6.0))
                v_mid = v_now + 6.0 * along_c
                # 2) budget perpendiculaire (pire cas, eps ~ 17 deg) :
                #    36 pe^2 + 12*eps*v_mid*pe + (v_mid^2 - v_max^2) <= 0
                c = v_mid ** 2 - self.v_max ** 2
                if c < 0.0:
                    b = 12.0 * 0.3 * v_mid
                    pe_max = (-b + float(np.sqrt(b * b - 144.0 * c))) / 72.0
                else:
                    pe_max = 0.0
                perp_norm = float(np.hypot(u_perp[0], u_perp[1]))
                if perp_norm > pe_max:
                    u_perp = u_perp * (pe_max / perp_norm)
                u = along_c * v_hat + u_perp
                ux, uy = float(u[0]), float(u[1])
            # poussee reellement appliquee ce pas (clamp de norme a 1)
            self._last_u_norm = min(1.0, float(np.hypot(ux, uy)))
        cosine, sine = np.cos(self.yaw_), np.sin(self.yaw_)
        forward = cosine * ux + sine * uy
        lateral = -sine * ux + cosine * uy
        scale = max(1.0, float(np.hypot(forward, lateral)))
        return np.array([forward / scale, lateral / scale])

    def compute_brake(self):
        """Freinage ACTIF pendant l'arret en zone : thrust = -KD * vitesse.

        Le drone n'attend pas que le frottement l'arrete : il pousse a
        contre-vitesse (acceleration jusqu'a ~6 px/pas^2), ce qui garantit
        l'arret quel que soit l'amortissement du simulateur.
        """
        self._last_u_norm = 0.0   # plus d'acceleration predite au resume
        ux = -self.KD_VELOCITY * self.velocity_[0]
        uy = -self.KD_VELOCITY * self.velocity_[1]
        cosine, sine = np.cos(self.yaw_), np.sin(self.yaw_)
        forward = cosine * ux + sine * uy
        lateral = -sine * ux + cosine * uy
        scale = max(1.0, float(np.hypot(forward, lateral)))
        return np.array([forward / scale, lateral / scale])

    def control(self):
        # 1) hook filtres : AVANT la commande (les sous-classes y tournent
        #    leurs filtres de Kalman et journalisent leurs estimations)
        self.update_filter()

        # 2) capteurs, avec repli blackout ; sans aucune position on ne
        #    fait rien
        if not self.update_estimate():
            return {"forward": 0.0, "lateral": 0.0,
                    "rotation": 0.0, "grasper": 0}

        # 3) avancement du circuit + journal du pas
        self._advance_waypoint()
        self._log_step()

        # 4) circuit termine : arret
        if self.wp_index >= len(self.trajectory):
            return {"forward": 0.0, "lateral": 0.0,
                    "rotation": 0.0, "grasper": 0}

        # 5) arret dans la zone (mode "stop") : freinage actif, cap tenu
        if self.state == "STOPPING":
            brake = self.compute_brake()
            return {"forward": brake[0], "lateral": brake[1],
                    "rotation": self.compute_heading(), "grasper": 0}

        # 6) loi PD (plafonnee a v_max) vers le waypoint courant
        self.goal = self.trajectory[self.wp_index]
        if self.heading_goal is None:
            self.heading_goal = self.yaw_
        thrust = self.compute_thrust()
        return {
            "forward": thrust[0],
            "lateral": thrust[1],
            "rotation": self.compute_heading(),
            "grasper": self.compute_grasper(),
        }

    # ---------------------------------------------------------------- affichage
    def _draw_zone_square(self, center):
        """Carre d'acceptation orange autour d'un waypoint.

        Double branche positionnelle : depuis arcade 3.0,
        draw_lbwh_rectangle_outline prend le COIN BAS-GAUCHE du
        rectangle ; avant, draw_rectangle_outline prenait le CENTRE.
        """
        x, y = float(center[0]), float(center[1])
        h = self.zone_half_size
        w = 2.0 * h
        if hasattr(arcade, "draw_lbwh_rectangle_outline"):
            arcade.draw_lbwh_rectangle_outline(
                x - h, y - h, w, w, (255, 165, 0), 2,  # left, bottom, width, height
            )
        else:
            arcade.draw_rectangle_outline(
                center_x=x, center_y=y, width=w, height=w,
                color=(255, 165, 0), border_width=2,
            )

    def draw_top_layer(self):
        # zones d'acceptation (carres orange) autour de chaque waypoint
        for wp in self.waypoints:
            self._draw_zone_square(wp)
        # waypoints du circuit (points violets)
        for wp in self.waypoints:
            arcade.draw_circle_filled(
                float(wp[0]), float(wp[1]), 4, (148, 0, 211))
        # cible courante mise en evidence (point magenta)
        if self.wp_index < len(self.trajectory):
            cur = self.trajectory[self.wp_index]
            arcade.draw_circle_filled(
                float(cur[0]), float(cur[1]), 6, (255, 0, 255))

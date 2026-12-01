"""
Drone du protocole « 6 cartes » (REPERE_PROTOCOLE_6_CARTES).

Cadre d'expérience uniquement : le drone suit un circuit déterministe de
checkpoints (tour 1 : arrêt réel dans chaque checkpoint ; tour 2 : traversée
continue). Il est piloté sur sa position RÉELLE
(SWARM_RESCUE_ALLOW_TRUE_STATE=1), donc sa trajectoire ne dépend d'aucun
bruit de capteur. Aucun filtre, aucun débruiteur n'est testé ici.

Le drone passe un checkpoint dès que sa position RÉELLE entre dans le carré
du checkpoint, puis rejoint le checkpoint suivant en ligne droite (le
chemin le plus court entre deux checkpoints).
"""

import os

import arcade
import numpy as np

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.utils.utils import normalize_angle

# Accélération maximale du drone du simulateur : force maximale 300
# (LINEAR_FORCE * LINEAR_SPEED_RATIO) pour une masse de 50, soit 6 px/pas².
A_MAX = 6.0


def _rectangle_outline(centre_x, centre_y, largeur, hauteur, couleur, epaisseur=2):
    """Rectangle en contour, compatible arcade 2.x et arcade 3.x."""
    if hasattr(arcade, "draw_lbwh_rectangle_outline"):  # arcade >= 3.0
        arcade.draw_lbwh_rectangle_outline(
            centre_x - largeur / 2, centre_y - hauteur / 2,
            largeur, hauteur, couleur, epaisseur,
        )
    elif hasattr(arcade, "draw_lrbt_rectangle_outline"):  # variante arcade 3.x
        arcade.draw_lrbt_rectangle_outline(
            centre_x - largeur / 2, centre_y - hauteur / 2,
            centre_x + largeur / 2, centre_y + hauteur / 2,
            couleur, epaisseur,
        )
    else:  # arcade 2.x
        arcade.draw_rectangle_outline(
            centre_x, centre_y, largeur, hauteur, couleur, epaisseur,
        )


class MyDroneCircuit(DroneAbstract):
    """
    Drone du protocole : circuit déterministe entre checkpoints, validé sur la
    position réelle. Tour 1 : arrêt réel de `stop_steps` pas dans chaque
    checkpoint. Tours suivants : traversée continue des mêmes checkpoints,
    sans arrêt.

    `nb_tours` (défaut 2) fixe le nombre de tours du circuit ;
    `arrets_tour1` (défaut True) active les arrêts du tour 1 (False : tous
    les tours sont continus).

    Loi de commande (voir le notebook pour le formalisme) :
        u_t = K (v*_t - v_t)  puis  c_t = u_t / a_max,
    avec plafond critique en freinage : ||c_t|| <= ||v_t|| / a_max,
    si bien que l'impulsion de freinage ne retire jamais plus de vitesse
    qu'il n'y en a (arrêt franc, sans oscillation autour de zéro).
    """

    RHO = 0.95                  # marge sur V_MAX : consigne = RHO * V_MAX
    K_SERVO = 3.0               # gain du servo en vitesse (par pas)
    K_CAP = 4.0                 # gain du contrôle de cap (commande par radian)
    VITESSE_ARRET_DEFAUT = 0.5  # norme de vitesse (px/pas) considérée arrêt

    COULEUR_ZONE = (64, 128, 255)
    COULEUR_CIBLE = (255, 64, 64)
    COULEUR_TRAIT = (170, 170, 170)

    def __init__(self, *, zones, zone_taille, stop_steps, v_max,
                 v_arret=None, timeout_segment=600,
                 nb_tours=2, arrets_tour1=True, **kwargs):
        super().__init__(**kwargs)

        if os.environ.get("SWARM_RESCUE_ALLOW_TRUE_STATE", "").strip().lower() \
                not in ("1", "true", "yes"):
            raise RuntimeError(
                "MyDroneCircuit pilote sur la position réelle : il faut poser "
                "os.environ['SWARM_RESCUE_ALLOW_TRUE_STATE'] = '1' avant le run "
                "(mécanisme officiel de débogage ; jamais pour une soumission)."
            )

        self.zones = [np.asarray(z, dtype=float) for z in zones]
        self.zone_taille = float(zone_taille)
        self.zone_half = self.zone_taille / 2.0
        self.stop_steps = int(stop_steps)
        self.v_max = float(v_max)
        self.v_arret = float(
            self.VITESSE_ARRET_DEFAUT if v_arret is None else v_arret)
        self.timeout_segment = int(timeout_segment)
        self.nb_tours = int(nb_tours)
        self.arrets_tour1 = bool(arrets_tour1)

        self.nb_zones = len(self.zones)
        self.nb_visites = self.nb_tours * self.nb_zones
        self.visite = 0                       # visite en cours (0 .. nb_visites)
        self.phase = "VOYAGE"                 # VOYAGE / FREIN / ARRET / FIN
        self.compteur_arret = 0
        self.compteur_segment = 0

        self.log = []          # un enregistrement par pas de simulation
        self.evenements = []  # transitions remarquables du protocole

    # ----------------------------------------------------- interface minimale

    def define_message_for_all(self):
        return None

    # ------------------------------------------------------------- protocole

    def _cible(self):
        return self.zones[self.visite % self.nb_zones]

    def _dans_zone(self, p):
        c = self._cible()
        return (abs(p[0] - c[0]) <= self.zone_half
                and abs(p[1] - c[1]) <= self.zone_half)

    def _evenement(self, nature):
        self.evenements.append(
            (self.elapsed_timestep, nature, self.visite, self.phase))

    def _visite_suivante(self, nature):
        self._evenement(nature)
        self.visite += 1
        self.compteur_segment = 0
        self.compteur_arret = 0
        self.phase = "FIN" if self.visite >= self.nb_visites else "VOYAGE"

    # ----------------------------------------------------------- commande

    def control(self):
        p = self.true_position()
        v = self.true_velocity()
        psi = self.true_angle()

        # consigne de vitesse (repère carte) et cap consigne
        v_des_x = v_des_y = 0.0
        cap_consigne = psi
        en_vol = False  # False : consigne nulle (freinage / maintien)

        if self.phase == "FIN":
            pass  # protocole terminé : freinage puis maintien sur place

        elif self.phase == "ARRET":
            # maintien actif sur place, puis départ après stop_steps pas
            self.compteur_arret += 1
            if self.compteur_arret >= self.stop_steps:
                self._visite_suivante("fin_arret")

        else:  # VOYAGE ou FREIN
            self.compteur_segment += 1

            if self.phase == "VOYAGE" and self._dans_zone(p):
                if self.visite < self.nb_zones and self.arrets_tour1:
                    # tour 1 : arrêt réel une fois arrivé dans le checkpoint
                    self.phase = "FREIN"
                    self._evenement("entree_zone_arret")
                else:
                    # tours suivants : traversée continue, pas d'arrêt
                    self._visite_suivante("traversee_zone")

            if self.phase == "VOYAGE":
                cible = self._cible()
                d = cible - p
                dist = float(np.hypot(d[0], d[1]))
                if dist > 1e-9:
                    v_consigne = self.RHO * self.v_max
                    v_des_x = v_consigne * d[0] / dist
                    v_des_y = v_consigne * d[1] / dist
                    cap_consigne = float(np.arctan2(d[1], d[0]))
                    en_vol = True

            elif self.phase == "FREIN":
                # freinage jusqu'à l'arrêt réel
                if float(np.hypot(v[0], v[1])) <= self.v_arret:
                    self.phase = "ARRET"
                    self.compteur_arret = 0
                    self._evenement("arret_effectif")

            # garde-fou : avance le protocole si un segment s'éternise
            if self.compteur_segment >= self.timeout_segment:
                self._visite_suivante("garde_fou_timeout")

        # servo en vitesse, exprimé en unités d'accélération puis en commande
        ux = self.K_SERVO * (v_des_x - v[0])
        uy = self.K_SERVO * (v_des_y - v[1])
        c_x = ux / A_MAX
        c_y = uy / A_MAX

        if not en_vol:
            # plafond critique : l'impulsion de freinage ne retire jamais
            # plus de vitesse qu'il n'y en a (pas d'oscillation autour de 0)
            norm_v = float(np.hypot(v[0], v[1]))
            norm_c = float(np.hypot(c_x, c_y))
            cap = norm_v / A_MAX
            if norm_c > cap > 0.0:
                c_x *= cap / norm_c
                c_y *= cap / norm_c

        # projection dans le repère du drone (avant / latéral)
        cos_p, sin_p = np.cos(psi), np.sin(psi)
        cmd_avant = cos_p * c_x + sin_p * c_y
        cmd_lat = -sin_p * c_x + cos_p * c_y

        # contrôle de cap
        ecart_cap = normalize_angle(cap_consigne - psi)
        cmd_rot = float(np.clip(self.K_CAP * ecart_cap, -1.0, 1.0))

        # journal (cadre d'expérience : aucune métrique n'est calculée ici)
        gps = self.measured_gps_position()
        self.log.append((self.elapsed_timestep,
                         float(p[0]), float(p[1]),
                         float(v[0]), float(v[1]),
                         None if gps is None else (float(gps[0]), float(gps[1])),
                         self.phase, self.visite))

        return {"forward": float(np.clip(cmd_avant, -1.0, 1.0)),
                "lateral": float(np.clip(cmd_lat, -1.0, 1.0)),
                "rotation": cmd_rot,
                "grasper": 0}

    # ------------------------------------------------------------- affichage

    def draw_top_layer(self):
        # segments du circuit (lignes droites entre checkpoints)
        for i in range(self.nb_zones):
            a = self.zones[i]
            b = self.zones[(i + 1) % self.nb_zones]
            arcade.draw_line(float(a[0]), float(a[1]),
                             float(b[0]), float(b[1]),
                             self.COULEUR_TRAIT, 1)
        # checkpoints du circuit
        for z in self.zones:
            _rectangle_outline(float(z[0]), float(z[1]),
                               2 * self.zone_half, 2 * self.zone_half,
                               self.COULEUR_ZONE, 2)
        # checkpoint cible courant
        if self.phase != "FIN":
            c = self._cible()
            _rectangle_outline(float(c[0]), float(c[1]),
                              2 * self.zone_half, 2 * self.zone_half,
                              self.COULEUR_CIBLE, 3)

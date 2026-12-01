"""
Drone du protocole embarquant DEUX débruiteurs GPS en parallèle : v1 (filtre
à biais d'état du notebook protocole) et v2 (variante adaptative, voir
debruiteur_v2.py). Les deux filtres sont alimentés des MÊMES capteurs au même
pas : la comparaison des MSE se fait à trajectoire strictement identique.

Le pilotage reste strictement celui du protocole, sur la position réelle :
les filtres sont PASSIFS. Aucune commande n'en dépend, la trajectoire reste
déterministe et identique à celle de MyDroneCircuit.
"""

from swarm_rescue.solutions.my_drone_circuit import MyDroneCircuit
from swarm_rescue.solutions.debruiteur import FiltreBiaisDEtat
from swarm_rescue.solutions.debruiteur_v2 import FiltreBiaisDEtatV2


class MyDroneCircuitDuo(MyDroneCircuit):
    """MyDroneCircuit + débruiteurs v1 et v2 passifs (mêmes capteurs)."""

    SIGMA_A_V1 = 2.0  # réglage du filtre v1 (identique au notebook protocole)
    SIGMA_A_V2 = 3.0  # réglage du filtre v2 (base ; le Q s'adapte aux transitions)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.filtre = FiltreBiaisDEtat(sigma_a=self.SIGMA_A_V1)
        self.filtre_v2 = FiltreBiaisDEtatV2(sigma_a=self.SIGMA_A_V2)
        # un enregistrement par pas et par filtre : (t, est_x, est_y, gps_dispo)
        self.journal_filtre = []     # v1
        self.journal_filtre_v2 = []  # v2

    def control(self):
        # protocole inchangé : pilotage sur l'état réel, journal du protocole
        cmd = super().control()

        # capteurs mesurés uniquement (jamais l'état réel), lus une seule fois
        gps = self.measured_gps_position()
        compas = self.measured_compass_angle()
        odo = self.odometer_values()
        odo_t = None if odo is None else (float(odo[0]), float(odo[1]),
                                          float(odo[2]))
        distances = self.lidar_values()
        angles = self.lidar_rays_angles()

        est1 = self.filtre.pas(gps=gps, compas=compas, odo=odo_t,
                               distances=distances, angles=angles)
        est2 = self.filtre_v2.pas(gps=gps, compas=compas, odo=odo_t,
                                  distances=distances, angles=angles)

        t = self.elapsed_timestep
        self.journal_filtre.append(
            (t,
             None if est1 is None else float(est1[0]),
             None if est1 is None else float(est1[1]),
             gps is not None))
        self.journal_filtre_v2.append(
            (t,
             None if est2 is None else float(est2[0]),
             None if est2 is None else float(est2[1]),
             gps is not None))
        return cmd

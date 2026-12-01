"""
Drone du protocole embarquant le débruiteur GPS (filtre à biais d'état).

Le pilotage reste strictement celui du protocole, sur la position réelle :
le filtre est PASSIF. Il tourne à chaque pas dans control(), lit uniquement
les capteurs mesurés (GPS, compas, odomètre, lidar) et journalise son
estimation. Aucune commande n'en dépend : la trajectoire reste déterministe
et identique à celle de MyDroneCircuit.
"""

from swarm_rescue.solutions.my_drone_circuit import MyDroneCircuit
from swarm_rescue.solutions.debruiteur import FiltreBiaisDEtat


class MyDroneCircuitFiltered(MyDroneCircuit):
    """MyDroneCircuit + débruiteur passif (voir debruiteur.py)."""

    SIGMA_A = 2.0  # seul paramètre de réglage du filtre (px/pas²)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.filtre = FiltreBiaisDEtat(sigma_a=self.SIGMA_A)
        # un enregistrement par pas : (t, est_x, est_y, gps_dispo)
        self.journal_filtre = []

    def control(self):
        # protocole inchangé : pilotage sur l'état réel, journal du protocole
        cmd = super().control()

        # capteurs mesurés uniquement (jamais l'état réel)
        gps = self.measured_gps_position()
        compas = self.measured_compass_angle()
        odo = self.odometer_values()
        odo_t = None if odo is None else (float(odo[0]), float(odo[1]),
                                          float(odo[2]))
        distances = self.lidar_values()
        angles = self.lidar_rays_angles()

        est = self.filtre.pas(gps=gps, compas=compas, odo=odo_t,
                              distances=distances, angles=angles)

        self.journal_filtre.append(
            (self.elapsed_timestep,
             None if est is None else float(est[0]),
             None if est is None else float(est[1]),
             gps is not None))
        return cmd

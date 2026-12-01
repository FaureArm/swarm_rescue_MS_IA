
"""
Débruiteur GPS v2 : filtre à biais d'état adaptatif (EKF, 8 états).

Corrections v2 par rapport à v1 (debruiteur.py), pour les cartes sans mur
(arene ouverte) où le GPS est le seul capteur d'ancrage absolu :

1. Odométrie en repère drone, bloc unique. v1 utilisait deux mesures
   polaires séparées (norme avec seuil nv > 0.05, direction avec seuil
   nv > 0.5) : aux arrêts et redémarrages du protocole, v_hat est proche
   de zéro, les seuils rendaient le bloc aveugle, la vitesse restait
   fausse pendant plusieurs pas et le filtre dérivait. v2 fusionne les
   deux mesures en un seul bloc cartésien :

       m  = dist * [cos(alpha), sin(alpha)]   (déplacement vu du cap)
       h(x) = R(-psi) v                       (v exprimé dans le repère drone)
       H_v = R(-psi),  H_psi = -J R(-psi) v   (Jacobien exact)

   R est diagonal dans le repère de la mesure : sigma_dist^2 le long
   du déplacement, (dist * sigma_alpha)^2 en travers, plus les termes
   de calage temporel (un pas de processus sigma_a^2 entre v_{t-1}
   mesuré et v_t estimé, une rotation dist^2 sigma_theta^2).
   Aucun seuil : le bloc est actif à l'arrêt comme en croisière, et
   informe à la fois la vitesse et le cap (utile sans compas).

2. Q adaptatif sur les transitions. L'accélération réelle est nulle
   en croisière et en pointe (jusqu'à ~11 px/pas^2) aux freinages et
   redémarrages. Un sigma_a uniforme est toujours mauvais : petit, la
   porte rejette la vérité aux transitions (pathologie observée sur la
   carte ouverte : ~15 % de pings GPS rejetés, dérive de 25 à 35 px) ;
   grand, le filtre devient myope et ne bat plus le GPS. Solution :
   sigma_a de base modeste (3 px/pas^2, honnête pour la croisière), et
   si l'innovation odomètre dépasse la porte chi^2, on gonfle P_vv le
   long de la direction de l'innovation exactement jusqu'à NIS = porte
   (inflation de covariance), puis on met à jour : la vérité (v a
   vraiment changé) est toujours absorbée.

3. Portes souples ("innovation clipping"). Pour gps, delta_gps et
   l'odométrie, un NIS au-dessus de la porte ne provoque plus un rejet
   (aveugle) mais un gonflage de R tel que NIS = porte exactement :
   correction faible mais non nulle, covariance non effondrée, pas
   d'enclenchement en spirale rejet -> dérive -> rejet. Le lidar garde
   sa sélection de murs par plus proche prédiction, inchangée.

État (8) : x = [px, py, vx, vy, psi, bx, by, dpsi]
    p : position (px), v : vitesse (px/pas), psi : cap (rad),
    b : biais GPS AR(1) (phi=0.98, std stationnaire 5 px/axe),
    dpsi : biais compas AR(1) (phi=0.98, 4 deg stationnaire).
"""

import numpy as np


def _deg(x):
    return float(x) * np.pi / 180.0


def _wrap(a):
    a = np.asarray(a, dtype=float)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class FiltreBiaisDEtatV2:
    """EKF à biais d'état, 8 états, numpy seul.

    Interface identique à v1 (FiltreBiaisDEtat) : definir_murs,
    definir_lancement, pas(gps, compas, odo, distances, angles).
    """

    MARQUEUR = "debruiteur_v2_repere_drone"

    PHI_B = 0.98
    SIGMA_B = 5.0
    PHI_C = 0.98
    SIGMA_DPSI = _deg(4.0)
    SIGMA_THETA = _deg(1.0)
    SIGMA_DIST = 0.2
    SIGMA_ALPHA = _deg(8.0)
    SIGMA_LIDAR = 2.5
    EPS = 1e-9
    PLANCHER_R = 1e-6   # plancher de variance de mesure (px^2)

    def __init__(self, sigma_a=3.0, r_gps=None, adaptatif=True):
        self.sigma_a = float(sigma_a)
        self.r_gps = float(r_gps) if r_gps else None
        self.adaptatif = bool(adaptatif)
        self.murs = []
        self.lancement = None
        self.x = None
        self.P = None
        self.prev_gps = None
        self.nb_pas = 0
        self.rejets = {}
        self.inflations = {}   # compteur des gonflements (portes souples, Q adaptatif)

    def definir_murs(self, murs):
        self.murs = [tuple(m) for m in murs]

    def definir_lancement(self, px, py, psi):
        self.lancement = (float(px), float(py), float(psi))

    def position(self):
        return None if self.x is None else (float(self.x[0]), float(self.x[1]))

    def _initialiser(self, gps, compas):
        if gps is not None:
            p0 = np.asarray(gps, dtype=float)
            if compas is not None:
                psi0, var_psi = float(compas), self.SIGMA_DPSI ** 2
            elif self.lancement is not None:
                psi0, var_psi = self.lancement[2], _deg(20.0) ** 2
            else:
                psi0, var_psi = 0.0, np.pi ** 2
            self.x = np.array([p0[0], p0[1], 0.0, 0.0, psi0, 0.0, 0.0, 0.0])
            self.P = np.diag([self.EPS, self.EPS, 4.0, 4.0, var_psi,
                              self.SIGMA_B ** 2, self.SIGMA_B ** 2,
                              self.SIGMA_DPSI ** 2])
            return True
        if self.lancement is not None:
            px, py, psi0 = self.lancement
            self.x = np.array([px, py, 0.0, 0.0, psi0, 0.0, 0.0, 0.0])
            self.P = np.diag([25.0, 25.0, 4.0, 4.0, _deg(5.0) ** 2,
                              self.SIGMA_B ** 2, self.SIGMA_B ** 2,
                              self.SIGMA_DPSI ** 2])
            return True
        return False

    def pas(self, gps=None, compas=None, odo=None, distances=None,
            angles=None):
        if self.x is None:
            if not self._initialiser(gps, compas):
                self.prev_gps = gps
                return None
        self.nb_pas += 1

        theta = 0.0 if odo is None else float(odo[2])
        F = np.eye(8)
        F[0, 2] = F[1, 3] = 1.0
        F[5, 5] = F[6, 6] = self.PHI_B
        F[7, 7] = self.PHI_C
        Q = np.zeros((8, 8))
        Q[2, 2] = Q[3, 3] = self.sigma_a ** 2
        Q[4, 4] = self.SIGMA_THETA ** 2
        Q[5, 5] = Q[6, 6] = self.SIGMA_B ** 2 * (1.0 - self.PHI_B ** 2)
        Q[7, 7] = self.SIGMA_DPSI ** 2 * (1.0 - self.PHI_C ** 2)
        self.x = F @ self.x
        self.x[4] = _wrap(self.x[4] + theta)
        self.P = F @ self.P @ F.T + Q

        # Ordre v2 : odomètre d'abord (l'information la plus fraîche sur
        # v et psi, y compris hors zone GPS), puis GPS, compas, lidar.
        if odo is not None:
            self._bloc_odometre(odo)
        if gps is not None:
            self._bloc_gps(gps)
        if compas is not None:
            self._bloc_compas(compas)
        if gps is not None and self.prev_gps is not None:
            self._bloc_delta_gps(gps, self.prev_gps)
        if distances is not None and self.murs:
            self._bloc_lidar(distances, angles)
        self.prev_gps = gps

        self.x[4] = _wrap(self.x[4])
        return (float(self.x[0]), float(self.x[1]), float(self.x[2]),
                float(self.x[3]), float(self.x[4]))

    # ------------------------------------------------------------------
    def _bloc_odometre(self, odo):
        """Déplacement du pas précédent, vu dans le repère du cap.

        m = dist * [cos(alpha), sin(alpha)], h(x) = R(-psi) v.
        Jacobien exact sur v et psi ; R diagonal dans le repère de la
        mesure. Politique adapt_v : Q adapté si la porte est dépassée.
        """
        dist, alpha = float(odo[0]), float(odo[1])
        if not np.isfinite(dist):
            return
        m = dist * np.array([np.cos(alpha), np.sin(alpha)])
        psi = float(self.x[4])
        cp, sp = np.cos(psi), np.sin(psi)
        Rz = np.array([[cp, sp], [-sp, cp]])          # R(-psi)
        dp_corps = Rz @ self.x[2:4]
        J = np.array([[0.0, -1.0], [1.0, 0.0]])
        H = np.zeros((2, 8))
        H[0:2, 2:4] = Rz
        H[0:2, 4] = -(J @ dp_corps)
        var_long = self.SIGMA_DIST ** 2 + self.PLANCHER_R
        var_trav = (dist ** 2) * (self.SIGMA_ALPHA ** 2
                                   + self.SIGMA_THETA ** 2) + self.PLANCHER_R
        R = np.diag([var_long, var_trav]) + (self.sigma_a ** 2) * np.eye(2)
        politique = "adapt_v" if self.adaptatif else "doux"
        self._corriger(m - dp_corps, H, R, "odo", politique=politique)

    def _bloc_gps(self, z):
        H = np.zeros((2, 8))
        H[0, 0] = H[0, 5] = 1.0
        H[1, 1] = H[1, 6] = 1.0
        y = np.asarray(z, dtype=float) - self.x[[0, 1]] - self.x[[5, 6]]
        R = ((self.r_gps ** 2) * np.eye(2)) if self.r_gps \
            else self.EPS * np.eye(2)
        self._corriger(y, H, R, "gps", politique="doux")

    def _bloc_compas(self, zc):
        H = np.zeros((1, 8))
        H[0, 4] = H[0, 7] = 1.0
        y = np.array([float(_wrap(zc - self.x[4] - self.x[7]))])
        self._corriger(y, H, np.array([[self.EPS]]), "compas")

    def _bloc_delta_gps(self, z, zprev):
        H = np.zeros((2, 8))
        H[0, 2] = H[1, 3] = 1.0
        y = (np.asarray(z, dtype=float) - np.asarray(zprev, dtype=float)
             - self.x[[2, 3]])
        R = (1.0 + self.sigma_a ** 2) * np.eye(2)
        self._corriger(y, H, R, "delta_gps", politique="doux")

    # ------------------------------------------------------------------
    def _bloc_lidar(self, distances, angles):
        d = np.asarray(distances, dtype=float)
        beta = np.asarray(angles, dtype=float)
        ok = np.isfinite(d) & (d > 1.0) & (d < 295.0)
        idx = np.flatnonzero(ok)
        if idx.size < 4:
            return
        p = self.x[:2]
        psi = self.x[4]
        eta = psi + beta[idx]
        u = np.stack([np.cos(eta), np.sin(eta)])
        d_sel = d[idx]
        nb = len(self.murs)

        dpred = np.full((nb, idx.size), np.inf)
        dvar = np.zeros((nb, idx.size))
        Ppp = self.P[0:2, 0:2]
        Pp_psi = self.P[0:2, 4]
        Ppsi = self.P[4, 4]
        for k, (n, c, smin, smax) in enumerate(self.murs):
            n = np.asarray(n, dtype=float)
            t = np.array([-n[1], n[0]])
            ndu = n @ u
            cnp = c - n @ p
            with np.errstate(divide="ignore", invalid="ignore"):
                dk = np.where(np.abs(ndu) > 0.2, cnp / ndu, np.nan)
            s_pred = t @ (p[:, None] + np.nan_to_num(dk)[None, :] * u)
            valide = (np.isfinite(dk) & (dk > 1.0) & (dk < 295.0)
                      & (s_pred > smin - 8.0) & (s_pred < smax + 8.0))
            A = -n[:, None] / ndu[None, :]
            uperp = np.stack([-u[1], u[0]])
            B = -dk * (n @ uperp) / ndu
            var = (np.sum(A * (Ppp @ A), axis=0)
                   + 2.0 * B * np.einsum("im,i->m", A, Pp_psi)
                   + (B ** 2) * Ppsi)
            dvar[k] = np.where(valide, np.maximum(var, 0.0), np.inf)
            dpred[k] = np.where(valide, dk, np.inf)

        porte = 3.0 * self.SIGMA_LIDAR + 3.0 * np.sqrt(dvar)
        ecart = np.abs(d_sel[None, :] - dpred)
        ecart[~np.isfinite(dpred)] = 1e9
        best = np.argmin(ecart, axis=0)
        colonne = np.arange(idx.size)
        bon = np.isfinite(dpred[best, colonne]) \
            & (ecart[best, colonne] < porte[best, colonne])

        for k, (n, c, smin, smax) in enumerate(self.murs):
            sel = np.flatnonzero(bon & (best == k))
            if sel.size < 3:
                continue
            if sel.size > 30:
                sel = sel[::int(np.ceil(sel.size / 30))]
            n = np.asarray(n, dtype=float)
            ui = u[:, sel]
            di = d_sel[sel]
            ndu = n @ ui
            cnp = c - n @ p
            h = cnp / ndu
            y = di - h
            H = np.zeros((sel.size, 8))
            H[:, 0] = -n[0] / ndu
            H[:, 1] = -n[1] / ndu
            uperp = np.stack([-ui[1], ui[0]])
            H[:, 4] = -h * (n @ uperp) / ndu
            R = (self.SIGMA_LIDAR ** 2) * np.eye(sel.size)
            self._corriger(y, H, R, "lidar_mur_%d" % k)

    # ------------------------------------------------------------------
    @staticmethod
    def _porte(m):
        return m + 5.0 * np.sqrt(2.0 * m)

    def _corriger(self, y, H, R, bloc, politique="dur"):
        y = np.asarray(y, dtype=float)
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)
        try:
            sol_y = np.linalg.solve(S, y)
        except np.linalg.LinAlgError:
            sol_y = np.linalg.pinv(S) @ y
        nis = float(y @ sol_y)
        lim = self._porte(len(y))

        if nis <= lim:
            try:
                K = np.linalg.solve(S, H @ self.P).T
            except np.linalg.LinAlgError:
                K = self.P @ H.T @ np.linalg.pinv(S)
            self._appliquer(y, H, R, K)
            return

        if politique == "dur":
            self.rejets[bloc] = self.rejets.get(bloc, 0) + 1
            return

        if politique == "doux":
            # R gonfle pour que NIS = porte exactement :
            # S' = S + (nis/lim - 1) * S  =>  NIS' = lim.
            R = R + (nis / lim - 1.0) * S
            self.inflations[bloc] = self.inflations.get(bloc, 0) + 1
            S = H @ self.P @ H.T + R
            S = 0.5 * (S + S.T)
            try:
                K = np.linalg.solve(S, H @ self.P).T
            except np.linalg.LinAlgError:
                K = self.P @ H.T @ np.linalg.pinv(S)
            self._appliquer(y, H, R, K)
            return

        # politique == "adapt_v" : gonfler P_vv le long de la direction de
        # l'innovation pour que NIS = porte (Sherman-Morrison :
        # NIS' = nis / (1 + c * nis / ||y||^2)), puis mettre à jour.
        ny2 = float(y @ y)
        if ny2 > 1e-12:
            c = (nis / lim - 1.0) * ny2 / nis
            u_dir = (y / np.sqrt(ny2))[:, None]
            self.P[2:4, 2:4] += c * (u_dir @ u_dir.T)
            self.inflations[bloc] = self.inflations.get(bloc, 0) + 1
            S = H @ self.P @ H.T + R
            S = 0.5 * (S + S.T)
        try:
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.pinv(S)
        self._appliquer(y, H, R, K)

    def _appliquer(self, y, H, R, K):
        self.x = self.x + K @ y
        self.x[4] = _wrap(self.x[4])
        I_KH = np.eye(8) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

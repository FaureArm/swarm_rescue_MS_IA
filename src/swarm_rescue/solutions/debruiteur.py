"""
Débruiteur GPS : filtre à biais d'état multi-capteurs (EKF, 8 états).

État (8) : x = [px, py, vx, vy, psi, bx, by, dpsi]

    p : position (px), v : vitesse (px/pas), psi : cap du drone (rad),
    b : biais du GPS, AR(1) de paramètre 0.98, écart-type stationnaire
        5 px par axe (valeurs de drone_sensors.py),
    dpsi : biais du compas, AR(1) de paramètre 0.98, 4 deg stationnaire.

Mesures, chacune utilisée seulement si elle est disponible (None sinon) :

    GPS         z = p + b             le bruit vit dans l'état, R ~ 0
    compas      z = psi + dpsi
    delta-GPS   z_t - z_{t-1} ~ v     le biais AR(1) se soustrait presque :
                Var(b_t - b_{t-1}) = 2 sigma_b^2 (1 - phi) ~ 1 px²
    odomètre    dist = ||v|| (blanc 0.2 px), alpha = atan2(v) - psi
                (blanc 8 deg), theta = delta psi (blanc 1 deg, utilisé pour
                la propagation du cap, disponible même sans GPS ni compas)
    lidar       pour chaque mur connu (n, c, smin, smax) :
                d = (c - n.p) / (n.u(psi + beta)), bruit blanc 2.5 px par
                rayon. Les murs sont fournis par le notebook (géométrie de
                la carte).

Zone sans GPS : le simulateur coupe GPS et compas ; l'odomètre et le lidar
restent actifs. Rien n'est jamais réinitialisé : la propagation continue
(cap propagé par theta, biais dérivant selon leur AR(1)), les corrections
disponibles continuent. Au retour du GPS, la covariance de biais accumulée
pendant la zone règle seule la vitesse de recollage.

Aucun import du simulateur : numpy seul, testable hors du simulateur.
"""

import numpy as np


def _deg(x):
    return float(x) * np.pi / 180.0


def _wrap(a):
    a = np.asarray(a, dtype=float)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class FiltreBiaisDEtat:
    """EKF à biais d'état, 8 états, numpy seul."""

    # --- bruits des capteurs (drone_sensors.py / drone_lidar.py) ---------
    PHI_B = 0.98             # AR(1) du biais GPS
    SIGMA_B = 5.0            # std stationnaire du biais GPS (px, par axe)
    PHI_C = 0.98             # AR(1) du biais compas
    SIGMA_DPSI = _deg(4.0)   # std stationnaire du biais compas (rad)
    SIGMA_THETA = _deg(1.0)  # bruit blanc de la rotation odométrique (rad)
    SIGMA_DIST = 0.2         # bruit blanc de la distance odométrique (px)
    SIGMA_ALPHA = _deg(8.0)  # bruit blanc de l'angle relatif odométrique (rad)
    SIGMA_LIDAR = 2.5        # bruit blanc par rayon lidar (px)
    EPS = 1e-9               # variance résiduelle des blocs à biais d'état

    def __init__(self, sigma_a=2.0):
        # sigma_a : bruit d'accélération du modèle (seul paramètre de réglage).
        # 2.0 px/pas² : les accélérations réelles du protocole sont <= 3
        # px/pas² ; en dessous (1.0) le filtre devient trop confiant dans son
        # modèle et rejette les mesures (divergence observée en test).
        self.sigma_a = float(sigma_a)
        self.murs = []          # [(n, c, smin, smax), ...]
        self.lancement = None   # (px, py, psi) si le GPS manque au départ
        self.x = None
        self.P = None
        self.prev_gps = None
        self.nb_pas = 0
        self.rejets = {}        # bloc -> nb de corrections rejetées (porte chi2)

    # ------------------------------------------------------- configuration

    def definir_murs(self, murs):
        """murs : liste de (n, c, smin, smax). La droite du mur est n.r = c
        (n unitaire), le mur occupe t.r dans [smin, smax] avec t = perp(n)."""
        self.murs = [tuple(m) for m in murs]

    def definir_lancement(self, px, py, psi):
        """Pose de lancement connue, utilisée seulement si aucun GPS n'est
        jamais disponible (sinon l'initialisation se fait sur le 1er ping)."""
        self.lancement = (float(px), float(py), float(psi))

    def position(self):
        return None if self.x is None else (float(self.x[0]), float(self.x[1]))

    # ------------------------------------------------------- initialisation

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
            # le 1er ping n'apprend que p + b : l'incertitude initiale vit
            # entièrement dans le biais (P_pp ~ 0, P_bb = std stationnaire)
            self.P = np.diag([self.EPS, self.EPS, 4.0, 4.0, var_psi,
                              self.SIGMA_B ** 2, self.SIGMA_B ** 2,
                              self.SIGMA_DPSI ** 2])
            return True
        if self.lancement is not None:
            px, py, psi0 = self.lancement
            self.x = np.array([px, py, 0.0, 0.0, psi0, 0.0, 0.0, 0.0])
            # pose de lancement connue à quelques px / degrés près ; le biais
            # GPS garde son incertitude stationnaire (il n'est jamais observé
            # avant le 1er ping, mais ne sert pas non plus avant)
            self.P = np.diag([25.0, 25.0, 4.0, 4.0, _deg(5.0) ** 2,
                              self.SIGMA_B ** 2, self.SIGMA_B ** 2,
                              self.SIGMA_DPSI ** 2])
            return True
        return False

    # ------------------------------------------------------------- un pas

    def pas(self, gps=None, compas=None, odo=None, distances=None,
            angles=None):
        """Un pas de filtre.

        gps : (x, y) ou None ; compas : rad ou None ;
        odo : (dist, alpha, theta) ou None ; distances : lidar (m,) ou
        None ; angles : angles des rayons lidar (m,).
        Retourne (px, py, vx, vy, psi) ou None tant que non initialisé.
        """
        if self.x is None:
            if not self._initialiser(gps, compas):
                self.prev_gps = gps
                return None
        self.nb_pas += 1

        # --- propagation (le cap est propagé par la rotation odométrique,
        #     disponible même dans une zone sans GPS ni compas)
        theta = 0.0 if odo is None else float(odo[2])
        F = np.eye(8)
        F[0, 2] = F[1, 3] = 1.0
        F[5, 5] = F[6, 6] = self.PHI_B
        F[7, 7] = self.PHI_C
        Q = np.zeros((8, 8))
        Q[2, 2] = Q[3, 3] = self.sigma_a ** 2
        Q[4, 4] = self.SIGMA_THETA ** 2
        Q[5, 5] = Q[6, 6] = \
            self.SIGMA_B ** 2 * (1.0 - self.PHI_B ** 2)
        Q[7, 7] = self.SIGMA_DPSI ** 2 * (1.0 - self.PHI_C ** 2)
        self.x = F @ self.x
        self.x[4] = _wrap(self.x[4] + theta)
        self.P = F @ self.P @ F.T + Q

        # --- corrections, uniquement pour les mesures disponibles
        if gps is not None:
            self._bloc_gps(gps)
        if compas is not None:
            self._bloc_compas(compas)
        if gps is not None and self.prev_gps is not None:
            self._bloc_delta_gps(gps, self.prev_gps)
        if odo is not None:
            self._bloc_odometre(odo)
        if distances is not None and self.murs:
            self._bloc_lidar(distances, angles)
        self.prev_gps = gps

        self.x[4] = _wrap(self.x[4])
        return (float(self.x[0]), float(self.x[1]), float(self.x[2]),
                float(self.x[3]), float(self.x[4]))

    # ---------------------------------------------------------- les blocs

    def _bloc_gps(self, z):
        # z = p + b, bruit dans l'état : R ~ 0
        H = np.zeros((2, 8))
        H[0, 0] = H[0, 5] = 1.0
        H[1, 1] = H[1, 6] = 1.0
        y = np.asarray(z, dtype=float) - self.x[[0, 1]] - self.x[[5, 6]]
        self._corriger(y, H, self.EPS * np.eye(2), "gps")

    def _bloc_compas(self, zc):
        # z = psi + dpsi
        H = np.zeros((1, 8))
        H[0, 4] = H[0, 7] = 1.0
        y = np.array([float(_wrap(zc - self.x[4] - self.x[7]))])
        self._corriger(y, H, np.array([[self.EPS]]), "compas")

    def _bloc_delta_gps(self, z, zprev):
        # z - zprev = v_{t-1} + (b_t - b_{t-1}), avec
        # Var(b_t - b_{t-1}) = 2 sigma_b^2 (1 - phi) ~ 1 px², plus l'écart
        # sigma_a^2 entre v_t et v_{t-1}
        H = np.zeros((2, 8))
        H[0, 2] = H[1, 3] = 1.0
        y = (np.asarray(z, dtype=float) - np.asarray(zprev, dtype=float)
             - self.x[[2, 3]])
        R = (1.0 + self.sigma_a ** 2) * np.eye(2)
        self._corriger(y, H, R, "delta_gps")

    def _bloc_odometre(self, odo):
        dist, alpha = float(odo[0]), float(odo[1])
        v = self.x[2:4]
        nv = float(np.hypot(v[0], v[1]))
        # dist : mesure de ||v|| ; l'odomètre moyenne sur le pas, d'où le
        # + (sigma_a / 2)^2 sur R (retard d'un demi-pas)
        if np.isfinite(dist) and nv > 0.05:
            H = np.zeros((1, 8))
            H[0, 2] = v[0] / nv
            H[0, 3] = v[1] / nv
            R = self.SIGMA_DIST ** 2 + (0.5 * self.sigma_a) ** 2
            self._corriger(np.array([dist - nv]), H,
                           np.array([[R]]), "odom_dist")
        # alpha : direction du déplacement relative au cap ; sauté à l'arrêt
        # (jacobian en 1/||v||^2, direction non informative)
        if np.isfinite(alpha) and nv > 0.5:
            H = np.zeros((1, 8))
            H[0, 2] = -v[1] / nv ** 2
            H[0, 3] = v[0] / nv ** 2
            H[0, 4] = -1.0
            h = np.arctan2(v[1], v[0]) - self.x[4]
            y = float(_wrap(alpha - h))
            R = self.SIGMA_ALPHA ** 2 + 0.09 ** 2
            self._corriger(np.array([y]), H, np.array([[R]]),
                           "odom_alpha")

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
        u = np.stack([np.cos(eta), np.sin(eta)])          # (2, m)
        d_sel = d[idx]
        nb = len(self.murs)

        # distance prédite à chaque mur et variance de cette prédiction,
        # pour l'association des rayons (porte de validation par rayon :
        # |d - d_pred| < 3 sigma_L + 3 sqrt(Var(d_pred)), la porte s'ouvre
        # donc toute seule quand l'incertitude d'état grossit)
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
            # Var(d_pred) = a P_pp a^T + 2 b a.P_p_psi + b^2 P_psi,
            # avec a = -n/(n.u) et b = dh/dpsi
            A = -n[:, None] / ndu[None, :]                # (2, m)
            uperp = np.stack([-u[1], u[0]])               # du/dpsi
            B = -dk * (n @ uperp) / ndu                   # (m,)
            var = (np.sum(A * (Ppp @ A), axis=0)
                   + 2.0 * B * np.einsum("im,i->m", A, Pp_psi)
                   + (B ** 2) * Ppsi)
            dvar[k] = np.where(valide, np.maximum(var, 0.0), np.inf)
            dpred[k] = np.where(valide, dk, np.inf)

        # association : mur dont la distance prédite est la plus proche,
        # à 3 sigma de bruit lidar + 3 sigma d'incertitude de prédiction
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
            if sel.size > 30:  # plafonnement du coût, sous-échantillonnage
                sel = sel[::int(np.ceil(sel.size / 30))]
            n = np.asarray(n, dtype=float)
            ui = u[:, sel]
            di = d_sel[sel]
            ndu = n @ ui
            cnp = c - n @ p
            h = cnp / ndu                       # distance prédite au mur
            y = di - h
            H = np.zeros((sel.size, 8))
            H[:, 0] = -n[0] / ndu                # d(h)/d(px)
            H[:, 1] = -n[1] / ndu                # d(h)/d(py)
            uperp = np.stack([-ui[1], ui[0]])    # du/d(psi)
            H[:, 4] = -h * (n @ uperp) / ndu     # d(h)/d(psi)
            R = (self.SIGMA_LIDAR ** 2) * np.eye(sel.size)
            self._corriger(y, H, R, "lidar_mur_%d" % k)

    # --------------------------------------------------------- correction

    @staticmethod
    def _porte(m):
        # quantile chi2 approché à ~99.5 % pour m degrés de liberté
        return m + 5.0 * np.sqrt(2.0 * m)

    def _corriger(self, y, H, R, bloc):
        """Mise à jour EKF (forme de Joseph). y : (m,), H : (m, 8), R : (m, m)."""
        y = np.asarray(y, dtype=float)
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)
        try:
            sol_y = np.linalg.solve(S, y)
        except np.linalg.LinAlgError:
            sol_y = np.linalg.pinv(S) @ y
        nis = float(y @ sol_y)
        if nis > self._porte(len(y)):
            self.rejets[bloc] = self.rejets.get(bloc, 0) + 1
            return
        try:
            K = np.linalg.solve(S, H @ self.P).T   # P H^T S^{-1}
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.pinv(S)
        self.x = self.x + K @ y
        self.x[4] = _wrap(self.x[4])
        I_KH = np.eye(8) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

"""
Débruiteur GPS « filtre à biais d'état AR(1) » (REPERE_DEBRUITEUR_AR1_6_CARTES,
REPERE_DEBRUITEUR_AR1_SET_FACES : version à faces dynamiques).

Filtre de Kalman étendu à 8 états :

    x = [px, py, vx, vy, bx, by, psi, dpsi]

où (bx, by) est le BIAIS du GPS, modélisé comme un bruit auto-régressif
d'ordre 1 (formulation de Bryson-Henrikson : le bruit corrélé entre dans
l'état, avec un bruit blanc de commande q = sigma² (1 - phi²)), et dpsi
est le biais AR(1) du compas. Le filtre connaît la physique du drone
(masse 50, force 300, amortissement 0.95 par pas) et l'entrée de commande
du pas écoulé : la prédiction est donc quasi déterministe.

Blocs de mise à jour, tous scalaires et séquentiels, dans cet ordre :

1. odomètre : le déplacement du pas écoulé, exprimé dans le repère du cap
   du DÉBUT du pas (l'angle alpha de l'odomètre est relatif au cap de
   début de pas). h = gamma_p * R(psi - theta) v, où gamma_p = 1.0233
   (la position avance de gamma_p fois la vitesse de FIN de pas) ;
2. GPS : z = p + b (le biais est dans l'état, R = bruit blanc résiduel) ;
3. compas : z = psi + dpsi ;
4. delta-GPS (optionnel, désactivé par défaut) ;
5. lidar (si des faces de mur sont fournies) : distance prédite au mur le
   plus plausible pour chaque rayon, jacobien exact en position et cap.

Portes souples partout (NIS > seuil -> gonfler R, jamais rejeter), sauf
le lidar qui utilise une porte de validation par rayon avec un plancher.

Le filtre est PASSIF : il ne reçoit que des mesures et la commande du pas
précédent, et ne renvoie que son estimation. Aucune boucle de commande ne
en dépend.

API :

    filtre = FiltreBiaisAR1(faces_murs=[...], sigma_a=0.5, kappa_odo=0.05)
    est = filtre.step(gps=(x, y) ou None,
                      compas=angle ou None,
                      odom=(dist, alpha, theta) ou None,
                      lidar=[(angle_rayon, distance ou None), ...] ou None,
                      cmd=(forward, lateral) du pas PRÉCÉDENT)

    est vaut (px_hat, py_hat), ou None tant qu'aucun ping GPS n'est arrivé.

Aides pour construire les faces lidar (segments de mur / rectangles) :

    faces_du_rectangle(xmin, xmax, ymin, ymax)
    faces_du_segment_mur(p1, p2, epaisseur)

Version « faces dynamiques » : la seule modification structurelle par
rapport au filtre du notebook de référence (Protocole_6_cartes_debruiteur_
AR1) est la méthode set_faces(faces), qui remplace en vol la liste des
faces lidar utilisées par le bloc lidar (faces extraites d'une carte des
murs construite par le drone, au lieu des faces lues dans les fichiers de
cartes). Le reste du filtre est inchangé au octet près.

Pur Python, aucune dépendance (stdlib seulement).
"""

import math


def _wrap(a):
    """Ramène un angle dans [-pi, pi]."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def faces_du_rectangle(xmin, xmax, ymin, ymax):
    """Les 4 faces (nx, ny, c, smin, smax) d'un rectangle plein.

    Convention : (nx, ny) est la normale SORTANTE du rectangle ; le plan de
    la face est  n.p = c ; (smin, smax) délimitent la face le long de son
    axe (x pour une face horizontale, y pour une face verticale).
    La face est visible depuis p (extérieur) si n.p > c, et un rayon de
    direction u l'atteint en d = (c - n.p) / (n.u) > 0 (donc n.u < 0).
    """
    return [
        (-1.0, 0.0, -xmin, ymin, ymax),   # face x = xmin
        (1.0, 0.0, xmax, ymin, ymax),     # face x = xmax
        (0.0, -1.0, -ymin, xmin, xmax),   # face y = ymin
        (0.0, 1.0, ymax, xmin, xmax),     # face y = ymax
    ]


def faces_du_segment_mur(p1, p2, epaisseur):
    """Faces d'un mur du simulateur (segment + épaisseur).

    Un NormalWall(p1, p2, t) du simulateur s'étend de t/2 au-delà de p1 et
    de p2 : c'est le rectangle englobant du segment prolongé, d'épaisseur
    t, centré sur le segment.
    """
    t = float(epaisseur)
    xs = (float(p1[0]), float(p2[0]))
    ys = (float(p1[1]), float(p2[1]))
    return faces_du_rectangle(min(xs) - t / 2, max(xs) + t / 2,
                              min(ys) - t / 2, max(ys) + t / 2)


class FiltreBiaisAR1:
    """Filtre de Kalman étendu à biais d'état AR(1) (GPS et compas)."""

    # indices des états
    IPX, IPY, IVX, IVY, IBX, IBY, IPSI, IDPSI = range(8)
    N = 8

    def __init__(self, *,
                 phi_gps=0.98, sigma_gps=5.0, r_gps=0.04,
                 sigma_a=1.5, kappa_odo=1.0,
                 sigma_dist=0.2, sigma_alpha=math.radians(8.0),
                 sigma_theta=math.radians(1.0),
                 phi_compas=0.98, sigma_compas=math.radians(4.0),
                 r_compas=0.0005,
                 r_delta_extra=None,
                 alpha_v=0.95, beta_v=0.57, gamma_p=1.0233,
                 faces_murs=None, r_lidar=7.0, portee_lidar=300.0,
                 seuil_nohit=295.0, porte_min_lidar=15.0,
                 porte_k=5.0, use_lidar=True, use_delta=False):
        # --- modèle de bruit GPS AR(1) (valeurs officielles du simulateur)
        self.phi = float(phi_gps)
        self.sigma_gps = float(sigma_gps)
        self.q_gps = self.sigma_gps ** 2 * (1.0 - self.phi ** 2)
        self.r_gps = float(r_gps)
        # --- bruit d'accélération résiduel (modèle de vitesse)
        self.sigma_a = float(sigma_a)
        self.kappa_odo = float(kappa_odo)
        # --- odomètre
        self.sigma_dist = float(sigma_dist)
        self.sigma_alpha = float(sigma_alpha)
        self.sigma_theta = float(sigma_theta)
        # --- compas AR(1)
        self.phi_c = float(phi_compas)
        self.sigma_compas = float(sigma_compas)
        self.q_compas = self.sigma_compas ** 2 * (1.0 - self.phi_c ** 2)
        self.r_compas = float(r_compas)
        # --- delta-GPS : Var(w)/phi^2 (dérive du biais) + alignement v
        if r_delta_extra is None:
            r_delta_extra = 2.0 * self.sigma_a ** 2
        self.r_delta = self.q_gps / self.phi ** 2 + float(r_delta_extra)
        self.c_delta = 1.0 - 1.0 / self.phi   # coefficient de b dans h(x)
        self.use_delta = bool(use_delta)
        # --- physique connue (entrée de commande du drone)
        self.alpha_v = float(alpha_v)
        self.beta_v = float(beta_v)
        self.gamma_p = float(gamma_p)
        # --- lidar
        self.faces = list(faces_murs) if faces_murs else []
        self.r_lidar = float(r_lidar)
        self.portee = float(portee_lidar)
        # un rayon qui ne touche rien renvoie exactement la portée (300 px)
        # dans le simulateur réel, puis le bruit gaussien (sigma 2.5 px) est
        # ajouté : les « sans contact » se lisent 300 +- 2.5. On ne peut donc
        # pas les distinguer par >= 299.5 ; on écarte les rayons au-dessus de
        # seuil_nohit (295 px par défaut), au prix de perdre les vrais murs
        # très lointains, peu informatifs.
        self.seuil_nohit = float(seuil_nohit)
        # porte de validation minimale pour un rayon lidar : garantie qu'un
        # état égaré reste rattrapable (sans plancher, la porte rétrécit
        # avec P et finit par rejeter précisément les rayons qui corrigent)
        self.porte_min_lidar = float(porte_min_lidar)
        self.use_lidar = bool(use_lidar) and bool(self.faces)
        # --- portes souples : NIS limite = chi2(1) + porte_k * sqrt(2)
        self.porte_k = float(porte_k)
        self.porte_1 = 3.841 + self.porte_k * math.sqrt(2.0)

        # --- état et covariance
        self.x = [0.0] * self.N
        self.P = [0.0] * (self.N * self.N)
        self.initialise = False
        self._gps_prec = None      # dernier ping GPS brut (delta-GPS)
        self.stats = {"gonflements": 0, "rayons_gardes": 0,
                      "rayons_rejetes": 0}

    # ------------------------------------------------- faces dynamiques

    def set_faces(self, faces):
        """Remplace la liste des faces lidar (API « faces dynamiques »).

        faces : itérable de quadruplets (nx, ny, c, smin, smax) en
        coordonnées monde. Utilisé par un drone qui extrait ses faces
        d'une carte des murs construite en vol (carte inconnue au
        concours) : sans appel à set_faces, le filtre garde les faces
        posées à la construction (comportement du notebook de référence).

        Effet de bord assumé : use_lidar repasse à True dès que la liste
        est non vide (au premier appel, la liste de construction est
        souvent vide et le bloc lidar inactif : c'est le transitoire
        normal « GPS + odomètre + compas » jusqu'à la première extraction).
        """
        self.faces = [tuple(f) for f in faces]
        self.use_lidar = bool(self.faces)

    # --------------------------------------------------- utilitaires internes

    def _clamp_P(self):
        """Symétrise P et garde les variances diagonales positives."""
        N = self.N
        P = self.P
        for i in range(N):
            base = i * N
            if P[base + i] < 1e-9:
                P[base + i] = 1e-9
            for j in range(i + 1, N):
                m = 0.5 * (P[base + j] + P[j * N + i])
                P[base + j] = m
                P[j * N + i] = m

    def _maj_scalaire(self, idx, h, y, R):
        """Mise à jour scalaire. idx : états concernés ; h : coefficients
        (h[a] * x[idx[a]]) ; y : innovation ; R : variance de mesure.
        Porte souple intégrée (gonflage de R au lieu du rejet)."""
        N = self.N
        x = self.x
        P = self.P
        # S = h P h^T + R
        S = R
        for ai in range(len(idx)):
            a = idx[ai]
            ha = h[ai]
            pa = a * N
            for bi in range(len(idx)):
                hb = h[bi]
                if hb != 0.0:
                    S += ha * P[pa + idx[bi]] * hb
        if S <= 1e-12:
            return
        nis = y * y / S
        if nis > self.porte_1:
            # porte souple : R += (nis/porte - 1) * S  =>  NIS ramené à porte
            S = S * nis / self.porte_1
            self.stats["gonflements"] += 1
        # Ph[k] = somme_a P[k][a] * h_a
        Ph = [0.0] * N
        for ai in range(len(idx)):
            a = idx[ai]
            ha = h[ai]
            if ha == 0.0:
                continue
            pa = a * N
            for k in range(N):
                Ph[k] += P[pa + k] * ha
        Ky = y / S
        for k in range(N):
            x[k] += Ph[k] * Ky
        # P = P - Ph Ph^T / S
        for r in range(N):
            pr = Ph[r]
            if pr == 0.0:
                continue
            base = r * N
            prS = pr / S
            for c in range(N):
                P[base + c] -= prS * Ph[c]
        self._clamp_P()

    # ------------------------------------------------------------- init

    def initDepuisGps(self, gps, compas=None):
        """Initialisation au premier ping GPS (+ compas s'il est là)."""
        self.x = [0.0] * self.N
        self.x[self.IPX] = float(gps[0])
        self.x[self.IPY] = float(gps[1])
        v = self.sigma_gps ** 2
        self.P = [0.0] * (self.N * self.N)
        for i in (self.IPX, self.IPY, self.IBX, self.IBY):
            self.P[i * self.N + i] = v
        for i in (self.IPX, self.IPY):
            j = i + 4                      # biais homologue
            self.P[i * self.N + j] = -v    # le ping fixe p + b exactement
            self.P[j * self.N + i] = -v
        for i in (self.IVX, self.IVY):
            self.P[i * self.N + i] = 25.0
        if compas is not None:
            self.x[self.IPSI] = _wrap(compas)
            vc = self.sigma_compas ** 2
            self.P[self.IPSI * self.N + self.IPSI] = vc
            self.P[self.IDPSI * self.N + self.IDPSI] = vc
            self.P[self.IPSI * self.N + self.IDPSI] = -vc
            self.P[self.IDPSI * self.N + self.IPSI] = -vc
        else:
            self.P[self.IPSI * self.N + self.IPSI] = math.pi ** 2
            self.P[self.IDPSI * self.N + self.IDPSI] = \
                self.sigma_compas ** 2
        self.initialise = True
        self._gps_prec = None

    # -------------------------------------------------------- prédiction

    def _prediction(self, theta, cmd):
        """Un pas de prédiction.

        theta : rotation odométrique du pas écoulé (mesurée) ;
        cmd   : (forward, lateral) normalisés de la commande du pas écoulé.

        Modèle (masse 50, force 300 = 100*3, amortissement espace 0.95 par
        pas, 10 sous-pas, force posée au premier sous-pas seulement) :

            v' = alpha_v v + beta_v R(psi) c        (alpha_v=0.95, beta_v=0.57)
            p' = p + gamma_p v'                    (gamma_p = 1.0233)
            b' = phi b                             (biais GPS AR(1))
            psi' = wrap(psi + theta)
            dpsi' = phi_c dpsi                     (biais compas AR(1))

        Bruits : sigma_a² sur (vx, vy), q_gps sur (bx, by), sigma_theta² sur
        psi (la rotation vient de l'odomètre), q_compas sur dpsi.
        """
        N = self.N
        x = self.x
        P = self.P
        cf, cl = cmd
        psi = x[self.IPSI]
        cp, sp = math.cos(psi), math.sin(psi)
        # v' = alpha_v v + beta_v R(psi) c
        dvx_dpsi = self.beta_v * (-sp * cf - cp * cl)
        dvy_dpsi = self.beta_v * (cp * cf - sp * cl)
        nvx = self.alpha_v * x[self.IVX] \
            + self.beta_v * (cp * cf - sp * cl)
        nvy = self.alpha_v * x[self.IVY] \
            + self.beta_v * (sp * cf + cp * cl)
        ph = self.phi
        phc = self.phi_c
        npsi = _wrap(psi + theta)
        x_pred = [x[self.IPX] + self.gamma_p * nvx,
                  x[self.IPY] + self.gamma_p * nvy,
                  nvx, nvy,
                  ph * x[self.IBX], ph * x[self.IBY],
                  npsi, phc * x[self.IDPSI]]
        # jacobien F = d x_pred / d x
        g_av = self.gamma_p * self.alpha_v
        g_bv = self.gamma_p * self.beta_v
        F = [[0.0] * N for _ in range(N)]
        F[self.IPX][self.IPX] = 1.0
        F[self.IPX][self.IVX] = g_av
        F[self.IPX][self.IPSI] = g_bv * (-sp * cf - cp * cl)
        F[self.IPY][self.IPY] = 1.0
        F[self.IPY][self.IVY] = g_av
        F[self.IPY][self.IPSI] = g_bv * (cp * cf - sp * cl)
        F[self.IVX][self.IVX] = self.alpha_v
        F[self.IVX][self.IPSI] = dvx_dpsi
        F[self.IVY][self.IVY] = self.alpha_v
        F[self.IVY][self.IPSI] = dvy_dpsi
        F[self.IBX][self.IBX] = ph
        F[self.IBY][self.IBY] = ph
        F[self.IPSI][self.IPSI] = 1.0
        F[self.IDPSI][self.IDPSI] = phc
        # bruits de processus (diagonaux)
        sa2 = self.sigma_a ** 2
        q = [0.0] * N
        q[self.IVX] = sa2
        q[self.IVY] = sa2
        q[self.IBX] = self.q_gps
        q[self.IBY] = self.q_gps
        q[self.IPSI] = self.sigma_theta ** 2
        q[self.IDPSI] = self.q_compas
        # P' = F P F^T + diag(q)
        FP = [row[:] for row in
              ([[0.0] * N for _ in range(N)])]
        for i in range(N):
            Fi = F[i]
            FPi = FP[i]
            for j in range(N):
                s = 0.0
                for k in range(N):
                    fik = Fi[k]
                    if fik != 0.0:
                        s += fik * P[k * N + j]
                FPi[j] = s
        for i in range(N):
            base = i * N
            for j in range(N):
                s = q[i] if i == j else 0.0
                for k in range(N):
                    fik = FP[i][k]
                    if fik != 0.0:
                        s += fik * F[j][k]
                P[base + j] = s
        # nouvel état
        for i in range(N):
            x[i] = x_pred[i]
        self._clamp_P()

    # ------------------------------------------------------------- lidar

    def _assoc_lidar(self, beta, d_mes):
        """Meilleure face pour un rayon : celle qui minimise |d_pred - d_mes|.

        Renvoie (w, d_pred, nx, ny, c, smin, smax) ou None.
        """
        px, py, psi = self.x[self.IPX], self.x[self.IPY], self.x[self.IPSI]
        ang = psi + beta
        ux, uy = math.cos(ang), math.sin(ang)
        meilleur = None
        for (nx, ny, c, smin, smax) in self.faces:
            w = nx * ux + ny * uy
            if w >= -1e-9:
                continue               # le rayon s'éloigne de cette face
            np_ = nx * px + ny * py
            if np_ <= c:
                continue               # côté intérieur de la face
            d_pred = (c - np_) / w
            if d_pred <= 0.0 or d_pred > self.portee:
                continue
            qx = px + d_pred * ux
            qy = py + d_pred * uy
            s = qy if ny == 0.0 else qx   # coordonnée le long de la face
            if s < smin or s > smax:
                continue
            delta = abs(d_pred - d_mes)
            if meilleur is None or delta < meilleur[0]:
                meilleur = (delta, d_pred, nx, ny, c, w, smin, smax)
        if meilleur is None:
            return None
        delta, d_pred, nx, ny, c, w, smin, smax = meilleur
        return (w, d_pred, nx, ny, c, smin, smax)

    def _maj_lidar(self, lidar):
        """lidar : liste [(angle_rayon, distance ou None), ...].

        Deux passes : (1) association de chaque rayon à sa face la plus
        plausible ; (2) application des mises à jour, les rayons LES PLUS
        PERPENDICULAIRES À LEUR FACE D'ABORD (|n.u| décroissant). Les rayons
        perpendiculaires portent une information de position pure
        (jacobien en psi nul) ; les rayons rasants portent surtout du cap.
        Traiter les rasants en premier laisse l'EKF séquentiel glisser le
        long du mode couplé (position, cap) et diverger ; les traiter en
        dernier ancre la position avant de corriger le cap. Une porte
        minimale garantit par ailleurs qu'un état égaré reste toujours
        rattrapable par les rayons qui le contredisent.
        """
        if not self.use_lidar or not lidar:
            return
        # passe 1 : association (sur l'état courant)
        rayons = []
        for beta, d_mes in lidar:
            if d_mes is None or d_mes >= self.seuil_nohit:
                continue
            a = self._assoc_lidar(beta, d_mes)
            if a is None:
                self.stats["rayons_rejetes"] += 1
                continue
            w, d_pred, nx, ny, c, smin, smax = a
            rayons.append((abs(w), beta, d_mes, nx, ny, c, smin, smax))
        # passe 2 : perpendiculaires d'abord, puis mise à jour séquentielle
        rayons.sort(key=lambda t: -t[0])
        for (_wabs, beta, d_mes, nx, ny, c, smin, smax) in rayons:
            x = self.x
            P = self.P
            N = self.N
            px, py, psi = x[self.IPX], x[self.IPY], x[self.IPSI]
            ang = psi + beta
            ux, uy = math.cos(ang), math.sin(ang)
            jx, jy = -uy, ux              # d u / d psi
            w = nx * ux + ny * uy
            if w >= -1e-9:
                self.stats["rayons_rejetes"] += 1
                continue
            np_ = nx * px + ny * py
            if np_ <= c:
                self.stats["rayons_rejetes"] += 1
                continue
            d_pred = (c - np_) / w
            if d_pred <= 0.0 or d_pred > self.portee:
                self.stats["rayons_rejetes"] += 1
                continue
            qx = px + d_pred * ux
            qy = py + d_pred * uy
            s = qy if ny == 0.0 else qx   # coordonnée le long de la face
            if s < smin or s > smax:
                self.stats["rayons_rejetes"] += 1
                continue
            delta = abs(d_pred - d_mes)
            # jacobien de d :  dp -> -n/w ;  dpsi -> -d_pred * (n.Ju)/w
            gpx = -nx / w
            gpy = -ny / w
            gpsi = -d_pred * (nx * jx + ny * jy) / w
            idx = [self.IPX, self.IPY, self.IPSI]
            g = [gpx, gpy, gpsi]
            var_d = 0.0
            for ai in range(3):
                a = idx[ai]
                pa = a * N
                for bi in range(3):
                    var_d += g[ai] * P[pa + idx[bi]] * g[bi]
            porte = 3.0 * math.sqrt(self.r_lidar) + 3.0 * math.sqrt(var_d)
            if porte < self.porte_min_lidar:
                porte = self.porte_min_lidar
            if delta > porte:
                self.stats["rayons_rejetes"] += 1
                continue
            self.stats["rayons_gardes"] += 1
            self._maj_scalaire(idx, g, d_mes - d_pred, self.r_lidar)

    # ------------------------------------------------------------- step

    def step(self, gps=None, compas=None, odom=None, lidar=None, cmd=None):
        """Un pas du filtre.

        gps    : ping GPS brut (x, y), ou None (zone sans GPS) ;
        compas : angle mesuré (radians), ou None ;
        odom   : (dist, alpha, theta) de l'odomètre, ou None ;
        lidar  : liste [(angle_rayon, distance_ou_None), ...] ;
        cmd    : (forward, lateral) normalisés de la commande du PAS
                 PRÉCÉDENT (entrée déterministe de la prédiction).

        Renvoie la position estimée (x, y), ou None tant que le filtre
        n'est pas initialisé (aucun ping GPS reçu).
        """
        if cmd is None:
            cmd = (0.0, 0.0)
        if not self.initialise:
            if gps is None:
                return None
            self.initDepuisGps(gps, compas)
            self._gps_prec = None
        else:
            theta = odom[2] if odom is not None else 0.0
            self._prediction(theta, cmd)

        x = self.x

        # ---- bloc 1 : odomètre (repère du drone) -------------------------
        # NB : l'odomètre mesure le déplacement du pas écoulé, relatif au
        # cap du DÉBUT du pas (psi - theta), et ce déplacement vaut
        # gamma_p * v_t (v_t = vitesse de fin de pas).
        if odom is not None:
            dist, alpha, _theta = odom
            m1 = dist * math.cos(alpha)
            m2 = dist * math.sin(alpha)
            psi0 = _wrap(x[self.IPSI] - _theta)
            cp, sp = math.cos(psi0), math.sin(psi0)
            g = self.gamma_p
            # h = gamma_p * R(-psi0) v
            h1 = g * (cp * x[self.IVX] + sp * x[self.IVY])
            h2 = g * (-sp * x[self.IVX] + cp * x[self.IVY])
            ka = self.kappa_odo * self.sigma_a ** 2
            R1 = self.sigma_dist ** 2 + ka
            R2 = (dist * self.sigma_alpha) ** 2 \
                + (dist * self.sigma_theta) ** 2 + ka
            # mesure 1 (longitudinale) : jacobien en (vx, vy, psi)
            self._maj_scalaire(
                [self.IVX, self.IVY, self.IPSI],
                [g * cp, g * sp, h2], m1 - h1, R1)
            # mesure 2 (transversale)
            self._maj_scalaire(
                [self.IVX, self.IVY, self.IPSI],
                [-g * sp, g * cp, -h1], m2 - h2, R2)

        # ---- bloc 2 : GPS : z = p + b --------------------------------------
        if gps is not None:
            self._maj_scalaire(
                [self.IPX, self.IBX], [1.0, 1.0],
                gps[0] - x[self.IPX] - x[self.IBX], self.r_gps)
            self._maj_scalaire(
                [self.IPY, self.IBY], [1.0, 1.0],
                gps[1] - x[self.IPY] - x[self.IBY], self.r_gps)

        # ---- bloc 3 : compas : z = psi + dpsi -------------------------------
        if compas is not None:
            y = _wrap(compas - x[self.IPSI] - x[self.IDPSI])
            self._maj_scalaire(
                [self.IPSI, self.IDPSI], [1.0, 1.0], y, self.r_compas)

        # ---- bloc 4 : delta-GPS (optionnel, désactivé par défaut : le
        #      GPS, l'odomètre et la structure de covariance suffisent,
        #      et le bloc verse la dérive du biais dans v quand il est actif)
        if self.use_delta and gps is not None \
                and self._gps_prec is not None:
            yx = (gps[0] - self._gps_prec[0]) \
                - self.gamma_p * x[self.IVX] \
                - self.c_delta * x[self.IBX]
            yy = (gps[1] - self._gps_prec[1]) \
                - self.gamma_p * x[self.IVY] \
                - self.c_delta * x[self.IBY]
            self._maj_scalaire(
                [self.IVX, self.IBX], [self.gamma_p, self.c_delta],
                yx, self.r_delta)
            self._maj_scalaire(
                [self.IVY, self.IBY], [self.gamma_p, self.c_delta],
                yy, self.r_delta)
        if gps is not None:
            self._gps_prec = (float(gps[0]), float(gps[1]))
        else:
            self._gps_prec = None   # coupure GPS : pas de delta au retour

        # ---- bloc 5 : lidar --------------------------------------------------
        if lidar:
            self._maj_lidar(lidar)

        return (self.x[self.IPX], self.x[self.IPY])


"""rl_l3_final_lab: rl_l3_final (gleiches Netz rl_l3_final.npz) + Grenz-Reflex fuer die Lab-Kaefiggrenzen.

Das Lab bricht ab, sobald die Drohne config env.track.safety_limits verlaesst (x +-2,5, y +-1,5, z > 2,0;
real_race_env.py), der Kurs-Sim erst bei +-3,0 / 2,5. Der Reflex sitzt zwischen Netz und Befehl:
Vorschau p + v * T_PRE; liegt sie weniger als MARGIN vor einer Grenze, wird die Beschleunigung in dieser Achse
Richtung Raummitte gesetzt: so stark, dass die Drohne vor der Grenze (minus STOP) zum Stehen kommt, die anderen Achsen bleiben beim Netzbefehl.
Parameter aus einer Suche (Kurs-Sim, Drone Racing/l3_neu/EXPERIMENTE.md): staerkeres Eingreifen kostet Gates (Rahmen).
Untergrenze z wird nicht behandelt (Boden).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.rl_l3_final import AH, AV, G, M0, TMAX, TMIN, RLFinal, frame, qmat, toW, z2rp

if TYPE_CHECKING:
    from numpy.typing import NDArray

T_PRE = 0.3  # s, Vorschau
MARGIN = (0.2, 0.2, 0.2)  # m je Achse x, y, z: Randstreifen vor der Grenze (bezogen auf die Vorschau); z 0,4 getestet: weniger Verletzungen, aber mehr Rahmen-Abstuerze
STOP = 0.05  # m, Sicherheitsabstand: hier soll die Drohne spaetestens stehen
KP = 0.0  # m/s^2 pro m Eindringtiefe (0: nur so stark bremsen, dass die Drohne vor der Grenze steht; mehr kostet Gates)
A_MAX = 16.0  # m/s^2, hoechstens so viel Reflex-Beschleunigung je Achse


class RLFinalLab(RLFinal):
    """rl_l3_final + Grenz-Reflex (Lab-Grenzen aus der Config)."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Netz laden, Lab-Grenzen lesen."""
        super().__init__(obs, info, config)
        assert self.mode == "acc", "Reflex ist fuer Netze mit Ausgang 'acc' gebaut"
        lim = config.env.track.safety_limits
        self.lo = np.asarray(lim["pos_limit_low"], float)
        self.hi = np.asarray(lim["pos_limit_high"], float)
        self.n_reflex = 0  # Schritte mit Eingriff (Diagnose)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Netz wie rl_l3_final, danach Reflex auf die Beschleunigung."""
        cmd = super().compute_control(obs, info)
        pos = np.asarray(obs["pos"], float)
        vel = np.asarray(obs["vel"], float)
        k = np.atleast_1d(np.asarray(obs["n_gates_passed"], int)).ravel()[:1]
        f = frame(k, np.asarray(obs["gates_pos"], float)[None], qmat(np.asarray(obs["gates_quat"], float)[None], np), np)
        u = toW(np.clip(self.out, -1.0, 1.0) * np.array([AH, AH, AV]), f, np)[0]  # Netzwunsch, Welt [m/s^2]
        hit = False
        pre = pos + vel * T_PRE
        for i, (lo, hi) in enumerate(zip(self.lo, self.hi)):
            sides = ((hi, 1.0), (lo, -1.0)) if i < 2 else ((hi, 1.0),)
            for lim, s in sides:
                d = s * (lim - pre[i])  # Vorschau-Abstand zur Grenze (> 0: noch drin)
                if d >= MARGIN[i]:
                    continue
                v_to = max(s * vel[i], 0.0)  # Geschwindigkeit Richtung Grenze
                room = max(s * (lim - pos[i]) - STOP, 0.03)
                a_need = v_to * v_to / (2.0 * room) + KP * (MARGIN[i] - d)
                a_ref = -s * min(a_need, A_MAX)
                u[i] = min(u[i], a_ref) if s > 0 else max(u[i], a_ref)
                hit = True
        if not hit:
            return cmd
        self.n_reflex += 1
        fz = max(u[2] + G, 2.0)
        u = np.array([u[0], u[1], fz])
        n = np.linalg.norm(u)
        z = (u / n)[None]
        thr = np.clip(n * M0, TMIN, TMAX)
        r, p = z2rp(z, np)
        self.la = np.concatenate([z, [[thr / 0.8]]], -1)  # Netz sieht den tatsaechlich gesendeten Befehl
        return np.array([r[0], p[0], 0.0, thr], dtype=np.float32)

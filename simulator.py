import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.tri as tri
from matplotlib.path import Path
from matplotlib.colors import TwoSlopeNorm, LogNorm, Normalize
from matplotlib.transforms import Bbox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# NumPy 2.x (np.trapezoid) and NumPy 1.x (np.trapz) compatible integration
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

_SUB_MAP = str.maketrans("0123456789ijpsm", "₀₁₂₃₄₅₆₇₈₉ᵢⱼₚₛₘ")


def _sub(text):
    """Convert digits and supported letters (i, j, p, s, m) to Unicode subscripts."""
    return str(text).translate(_SUB_MAP)


# ==============================================================================
# 1. GRAPH & PINNED LAPLACIAN MATRIX UTILITIES (L_f = L + P)
# ==============================================================================

def generate_default_chain_Lf(N):
    """Default unidirectional pinned chain (L -> F1 -> F2 -> ... -> FN)."""
    L = np.zeros((N, N))
    P = np.zeros((N, N))
    P[0, 0] = 1.0
    for i in range(1, N):
        L[i, i], L[i, i - 1] = 1.0, -1.0
    return L + P


def toggle_directed_edge(Lf, src_node, dst_node):
    """Toggle directed edge (src_node -> dst_node). 0 = Leader (L), 1..N = Followers."""
    N = Lf.shape[0]
    if dst_node == 0 or src_node == dst_node or not (0 <= src_node <= N and 1 <= dst_node <= N):
        return Lf
    Lf_new = Lf.copy()
    i = dst_node - 1
    if src_node == 0:
        p_i = np.sum(Lf_new[i, :])
        Lf_new[i, i] += -p_i if p_i > 1e-4 else 1.0
    else:
        j = src_node - 1
        if Lf_new[i, j] < -1e-4:
            w = -Lf_new[i, j]
            Lf_new[i, j] = 0.0
            Lf_new[i, i] -= w
        else:
            Lf_new[i, j] = -1.0
            Lf_new[i, i] += 1.0
    return Lf_new


def get_follower_blues(N):
    if N <= 1:
        return [cm.Blues(0.85)]
    return [cm.Blues(val) for val in np.linspace(0.92, 0.42, N)]


# ==============================================================================
# 2. D-DECOMPOSITION (FULL POCKET)
# ==============================================================================

def compute_crb_curve_damped(eig, tau, c_damp, num_pts=3000):
    """
    Full D-decomposition CRB for s^2 + c*s + lambda_i*(K_d*s + K_\mathrm{p})*e^(-s*tau) = 0.
    Retains the entire K_\mathrm{p} >= 0 primary stability pocket (including K_d < 0 when c > 0).
    """
    alpha, beta = np.real(eig), np.imag(eig)
    mag_sq = alpha**2 + beta**2
    if mag_sq < 1e-12 or alpha <= 1e-9:
        return np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), 0.0

    tau_eff = max(tau, 1e-6)
    theta = np.linspace(1e-5, np.pi, num_pts)
    omega = theta / tau_eff

    A_re = omega**2 * np.cos(theta) + c_damp * omega * np.sin(theta)
    A_im = omega**2 * np.sin(theta) - c_damp * omega * np.cos(theta)

    kp_w = (A_re * alpha + A_im * beta) / mag_sq
    kd_w = ((A_im * alpha - A_re * beta) / mag_sq) / omega

    valid = np.where(kp_w >= 0.0)[0]
    if len(valid) < 3:
        return np.array([0.0]), np.array([0.0]), kp_w, kd_w, 0.0

    splits = np.where(np.diff(valid) > 1)[0]
    seg = valid[:splits[0] + 1] if len(splits) > 0 else valid

    kp_seg = kp_w[seg]
    kd_seg = kd_w[seg]

    kp_poly = np.concatenate(([0.0], kp_seg, [0.0]))
    kd_poly = np.concatenate(([kd_seg[0]], kd_seg, [kd_seg[-1]]))

    area = 0.5 * np.abs(np.dot(kp_poly, np.roll(kd_poly, 1)) - np.dot(kd_poly, np.roll(kp_poly, 1)))
    return kp_poly, kd_poly, kp_seg, kd_seg, area


# ==============================================================================
# 3. STRING STABILITY METRIC (ALL DIRECTED EDGES) & RK4 DDE SOLVERS
# ==============================================================================

def compute_peak_ratio(e_followers, Lf):
    """
    All-edge string stability peak ratio across every directed follower-to-follower
    edge (j -> i where Lf[i, j] < 0, i != j): R_peak = max (||e_i||_inf / ||e_j||_inf).
    Returns (R_peak, worst_edge_label).
    """
    N = Lf.shape[0]
    dst_idx, src_idx = np.where((Lf < -1e-4) & (~np.eye(N, dtype=bool)))
    if len(dst_idx) == 0:
        return 0.0, "no edge"

    peaks = np.nanmax(np.abs(e_followers), axis=0)
    max_ratio = 0.0
    worst_edge = "-"
    for i, j in zip(dst_idx, src_idx):
        if peaks[j] > 1e-7:
            ratio = peaks[i] / peaks[j]
            if ratio > max_ratio:
                max_ratio = ratio
                worst_edge = f"F{j + 1}->F{i + 1}"
    return float(max_ratio), worst_edge


def simulate_single_rk4_damped(Lf, tau, c_damp, kp, kd, t_max, e0_followers, v0_followers):
    """
    Integrates: d^2e/dt^2 + c*de/dt + K_d*L_f*de/dt(t-tau) + K_\mathrm{p}*L_f*e(t-tau) = 0.
    Returns (t_out, e_out, v_out, u_out, J_u_raw, Ju_per_sat, R_peak, worst_edge, diverged).
    """
    N = Lf.shape[0]
    e_0 = np.array(e0_followers, dtype=float)
    v_0 = np.array(v0_followers, dtype=float)

    max_eig = max(1.0, np.max(np.abs(np.linalg.eigvals(Lf))))
    omega_est = np.sqrt(max(1.0, max_eig * abs(kp))) + max_eig * abs(kd) + abs(c_damp)
    dt_base = min(t_max / 600.0, 0.05 / max(1.0, omega_est))
    dt_base = max(dt_base, t_max / 4000.0)

    if tau >= 0.5 * dt_base:
        half_steps_per_tau = max(2, int(2 * np.round(tau / dt_base)))
        dt_half = tau / half_steps_per_tau
        dt = 2.0 * dt_half
        K_delay_half = half_steps_per_tau
    else:
        dt = dt_base
        dt_half = dt / 2.0
        K_delay_half = 0

    num_steps = int(np.ceil(t_max / dt))
    total_half_pts = K_delay_half + 2 * num_steps + 1

    e_hist = np.zeros((total_half_pts, N))
    v_hist = np.zeros((total_half_pts, N))
    e_hist[K_delay_half] = e_0
    v_hist[K_delay_half] = v_0

    t_out = np.arange(num_steps + 1) * dt
    e_out = np.full((num_steps + 1, N), np.nan)
    v_out = np.full((num_steps + 1, N), np.nan)
    u_out = np.full((num_steps + 1, N), np.nan)
    e_out[0] = e_0
    v_out[0] = v_0

    Lf_T = Lf.T
    diverged = False

    for step in range(num_steps):
        idx = K_delay_half + 2 * step
        e_curr, v_curr = e_hist[idx], v_hist[idx]

        if K_delay_half > 0:
            e_del_0, v_del_0       = e_hist[idx - K_delay_half], v_hist[idx - K_delay_half]
            e_del_half, v_del_half = e_hist[idx + 1 - K_delay_half], v_hist[idx + 1 - K_delay_half]
            e_del_1, v_del_1       = e_hist[idx + 2 - K_delay_half], v_hist[idx + 2 - K_delay_half]

            u_0    = -(kp * (e_del_0 @ Lf_T)    + kd * (v_del_0 @ Lf_T))
            u_half = -(kp * (e_del_half @ Lf_T) + kd * (v_del_half @ Lf_T))
            u_1    = -(kp * (e_del_1 @ Lf_T)    + kd * (v_del_1 @ Lf_T))
            u_out[step] = u_0

            k1_e, k1_v = v_curr, u_0 - c_damp * v_curr
            k2_e = v_curr + 0.5 * dt * k1_v
            k2_v = u_half - c_damp * k2_e
            k3_e = v_curr + 0.5 * dt * k2_v
            k3_v = u_half - c_damp * k3_e
            k4_e = v_curr + dt * k3_v
            k4_v = u_1 - c_damp * k4_e

            e_next = e_curr + (dt / 6.0) * (k1_e + 2 * k2_e + 2 * k3_e + k4_e)
            v_next = v_curr + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
            e_mid = 0.5 * (e_curr + e_next) + (dt / 8.0) * (v_curr - v_next)
            v_mid = 0.5 * (v_curr + v_next) + (dt / 8.0) * (k1_v - k4_v)
        else:
            u_0 = -(kp * (e_curr @ Lf_T) + kd * (v_curr @ Lf_T))
            u_out[step] = u_0
            k1_e, k1_v = v_curr, u_0 - c_damp * v_curr
            e_2, v_2 = e_curr + 0.5 * dt * k1_e, v_curr + 0.5 * dt * k1_v
            k2_e = v_curr + 0.5 * dt * k1_v
            k2_v = -(kp * (e_2 @ Lf_T) + kd * (v_2 @ Lf_T)) - c_damp * k2_e
            e_3, v_3 = e_curr + 0.5 * dt * k2_e, v_curr + 0.5 * dt * k2_v
            k3_e = v_curr + 0.5 * dt * k2_v
            k3_v = -(kp * (e_3 @ Lf_T) + kd * (v_3 @ Lf_T)) - c_damp * k3_e
            e_4, v_4 = e_curr + dt * k3_e, v_curr + dt * k3_v
            k4_e = v_curr + dt * k3_v
            k4_v = -(kp * (e_4 @ Lf_T) + kd * (v_4 @ Lf_T)) - c_damp * k4_e

            e_next = e_curr + (dt / 6.0) * (k1_e + 2 * k2_e + 2 * k3_e + k4_e)
            v_next = v_curr + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
            e_mid, v_mid = 0.5 * (e_curr + e_next), 0.5 * (v_curr + v_next)

        if (
            np.max(np.abs(e_next)) > 1e100
            or np.max(np.abs(u_0)) > 1e100
            or not np.all(np.isfinite(e_next))
            or not np.all(np.isfinite(v_next))
        ):
            diverged = True
            break

        e_hist[idx + 1], v_hist[idx + 1] = e_mid, v_mid
        e_hist[idx + 2], v_hist[idx + 2] = e_next, v_next
        e_out[step + 1] = e_next
        v_out[step + 1] = v_next

    if not diverged:
        e_del_last = e_hist[K_delay_half + 2 * num_steps - K_delay_half]
        v_del_last = v_hist[K_delay_half + 2 * num_steps - K_delay_half]
        u_out[-1] = -(kp * (e_del_last @ Lf_T) + kd * (v_del_last @ Lf_T))
        Ju_per_sat = _trapezoid(u_out**2, t_out, axis=0)
        J_u_raw = float(np.mean(Ju_per_sat))
        R_peak, worst_edge = compute_peak_ratio(e_out, Lf)
    else:
        Ju_per_sat = np.full(N, np.nan)
        J_u_raw = np.nan
        R_peak = np.nan
        worst_edge = "diverged"

    return t_out, e_out, v_out, u_out, J_u_raw, Ju_per_sat, R_peak, worst_edge, diverged


def evaluate_grid_dimless_damped_rk4(Lf, kp_vec, kd_vec, tau, c_damp, t_max, e_0, v_0):
    M = len(kp_vec)
    N = Lf.shape[0]
    if M == 0:
        return np.array([]), np.array([])

    tau_eff = max(tau, 1e-6)
    kp_tilde_col = (kp_vec * (tau_eff**2))[:, None]
    kd_tilde_col = (kd_vec * tau_eff)[:, None]
    c_tilde      = c_damp * tau_eff
    v_0_tilde    = tau_eff * v_0

    half_steps_per_tau = 32
    dt_tilde_half = 1.0 / half_steps_per_tau
    dt_tilde = 2.0 * dt_tilde_half
    K_delay_half = half_steps_per_tau
    t_tilde_max = t_max / tau_eff
    num_steps = max(1, int(np.ceil(t_tilde_max / dt_tilde)))
    total_half_pts = K_delay_half + 2 * num_steps + 1

    e_hist = np.zeros((total_half_pts, M, N), dtype=np.float64)
    v_hist = np.zeros((total_half_pts, M, N), dtype=np.float64)
    e_hist[K_delay_half, :, :] = e_0[None, :]
    v_hist[K_delay_half, :, :] = v_0_tilde[None, :]

    Lf_T = Lf.T
    J_tilde_effort = np.zeros(M, dtype=np.float64)
    diverged_mask = np.zeros(M, dtype=bool)

    for step in range(num_steps):
        idx = K_delay_half + 2 * step
        e_del_0, v_del_0       = e_hist[idx - K_delay_half], v_hist[idx - K_delay_half]
        e_del_half, v_del_half = e_hist[idx + 1 - K_delay_half], v_hist[idx + 1 - K_delay_half]
        e_del_1, v_del_1       = e_hist[idx + 2 - K_delay_half], v_hist[idx + 2 - K_delay_half]

        u_0    = -(kp_tilde_col * (e_del_0 @ Lf_T)    + kd_tilde_col * (v_del_0 @ Lf_T))
        u_half = -(kp_tilde_col * (e_del_half @ Lf_T) + kd_tilde_col * (v_del_half @ Lf_T))
        u_1    = -(kp_tilde_col * (e_del_1 @ Lf_T)    + kd_tilde_col * (v_del_1 @ Lf_T))

        e_curr, v_curr = e_hist[idx], v_hist[idx]
        k1_e, k1_v = v_curr, u_0 - c_tilde * v_curr
        k2_e = v_curr + 0.5 * dt_tilde * k1_v
        k2_v = u_half - c_tilde * k2_e
        k3_e = v_curr + 0.5 * dt_tilde * k2_v
        k3_v = u_half - c_tilde * k3_e
        k4_e = v_curr + dt_tilde * k3_v
        k4_v = u_1 - c_tilde * k4_e

        e_next = e_curr + (dt_tilde / 6.0) * (k1_e + 2 * k2_e + 2 * k3_e + k4_e)
        v_next = v_curr + (dt_tilde / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        e_mid  = 0.5 * (e_curr + e_next) + (dt_tilde / 8.0) * (v_curr - v_next)
        v_mid  = 0.5 * (v_curr + v_next) + (dt_tilde / 8.0) * (k1_v - k4_v)

        bad = (
            (np.max(np.abs(e_next), axis=1) > 1e100)
            | (np.max(np.abs(u_0), axis=1) > 1e100)
            | (np.max(np.abs(u_1), axis=1) > 1e100)
            | (~np.all(np.isfinite(e_next), axis=1))
            | (~np.all(np.isfinite(v_next), axis=1))
        )
        diverged_mask |= bad
        if np.any(diverged_mask):
            e_next[diverged_mask] = 0.0
            v_next[diverged_mask] = 0.0
            e_mid[diverged_mask], v_mid[diverged_mask] = 0.0, 0.0
            u_0[diverged_mask] = 0.0
            u_1[diverged_mask] = 0.0

        u_sq_0 = np.sum(u_0**2, axis=1)
        u_sq_1 = np.sum(u_1**2, axis=1)
        J_tilde_effort += (0.5 * (u_sq_0 + u_sq_1) * dt_tilde) / N

        e_hist[idx + 1], v_hist[idx + 1] = e_mid, v_mid
        e_hist[idx + 2], v_hist[idx + 2] = e_next, v_next

    J_effort_phys = J_tilde_effort / (tau_eff**3)
    J_effort_phys[diverged_mask] = np.nan

    e_main = e_hist[K_delay_half::2, :, :]
    dst_idx, src_idx = np.where((Lf < -1e-4) & (~np.eye(N, dtype=bool)))
    if len(dst_idx) > 0:
        peaks_grid = np.max(np.abs(e_main), axis=0)      # (M, N)
        src_peaks  = peaks_grid[:, src_idx]              # (M, E)
        dst_peaks  = peaks_grid[:, dst_idx]              # (M, E)
        edge_ratios = np.where(
            src_peaks > 1e-7,
            dst_peaks / np.maximum(src_peaks, 1e-12),
            0.0
        )
        r_peak_grid = np.max(edge_ratios, axis=1)
    else:
        r_peak_grid = np.zeros(M, dtype=np.float64)
    r_peak_grid[diverged_mask] = np.nan

    return J_effort_phys, r_peak_grid


# ==============================================================================
# 4. CUSTOM LABELED TOGGLE WIDGET
# ==============================================================================

class LabeledToggle(ttk.Frame):
    """Two-sided labeled pill toggle switch."""

    def __init__(
        self, parent, left_text, right_text,
        left_color="#2b8a3e", right_color="#d9480f",
        initial=False, command=None
    ):
        super().__init__(parent)
        self.state = bool(initial)  # False = left, True = right
        self.left_color = left_color
        self.right_color = right_color
        self.command = command

        self.lbl_left = tk.Label(self, text=left_text, cursor="hand2")
        self.lbl_left.pack(side=tk.LEFT, padx=(0, 5))

        bg_col = ttk.Style().lookup("TFrame", "background") or self.winfo_toplevel().cget("bg")
        self.w, self.h = 40, 20
        self.canvas = tk.Canvas(
            self, width=self.w, height=self.h,
            bg=bg_col, highlightthickness=0, cursor="hand2"
        )
        self.canvas.pack(side=tk.LEFT)

        self.lbl_right = tk.Label(self, text=right_text, cursor="hand2")
        self.lbl_right.pack(side=tk.LEFT, padx=(5, 0))

        self.lbl_left.bind("<Button-1>", lambda e: self.set(False, trigger=True))
        self.lbl_right.bind("<Button-1>", lambda e: self.set(True, trigger=True))
        self.canvas.bind("<Button-1>", lambda e: self.set(not self.state, trigger=True))

        self._draw()

    def get(self):
        return self.state

    def set(self, val, trigger=False):
        val = bool(val)
        changed = (val != self.state)
        self.state = val
        self._draw()
        if trigger and changed and self.command is not None:
            self.command(self.state)

    def _draw(self):
        c = self.canvas
        c.delete("all")
        track_col = self.right_color if self.state else self.left_color
        r = self.h // 2
        c.create_oval(1, 1, self.h - 1, self.h - 1, fill=track_col, outline=track_col)
        c.create_oval(self.w - self.h + 1, 1, self.w - 1, self.h - 1, fill=track_col, outline=track_col)
        c.create_rectangle(r, 1, self.w - r, self.h - 1, fill=track_col, outline=track_col)

        pad = 3
        knob_d = self.h - 2 * pad
        x0 = (self.w - pad - knob_d) if self.state else pad
        c.create_oval(x0, pad, x0 + knob_d, pad + knob_d, fill="white", outline="")

        if self.state:
            self.lbl_left.config(font=("Segoe UI", 11, "normal"), fg="#666666")
            self.lbl_right.config(font=("Segoe UI", 11, "bold"), fg=self.right_color)
        else:
            self.lbl_left.config(font=("Segoe UI", 11, "bold"), fg=self.left_color)
            self.lbl_right.config(font=("Segoe UI", 11, "normal"), fg="#666666")


# ==============================================================================
# 5. SCROLLABLE TKINTER + MATPLOTLIB INTERACTIVE APPLICATION
# ==============================================================================

class SatelliteFormationSimulatorApp:
    DEFAULTS = {
        "N": 3,
        "tau": 0.1,
        "c_damp": 0.0,
        "t_max": 10.0,
        "kp1": 10.0,
        "kd1": 4.0,
        "kp2": 0.0,
        "kd2": 0.0,
    }
    
    COL_TOPO = "#2b8a3e"   # Green
    COL_IC   = "#ff922b"   # Orange
    COL_SIM1 = "#c92a2a"   # Red
    COL_SIM2 = "#0011FF"   # Black

    def _validate_number(self, new_val, allow_negative=True):
        if new_val == "":
            return True
        if " " in new_val:
            return False
        s = new_val.replace(",", ".")
        if allow_negative and s in ("-", "-."):
            return True
        if s == ".":
            return True
        try:
            val = float(s)
            if not allow_negative and val < 0:
                return False
            return True
        except ValueError:
            return False

    def __init__(self, root):
        self.root = root
        self.root.title("Satellite Formation Time-Delayed PD Control & String Stability Analyzer")
        self.root.geometry("1460x920")

        # Model state
        self.Lf = generate_default_chain_Lf(self.DEFAULTS["N"])
        self.tau = self.DEFAULTS["tau"]
        self.c_damp = self.DEFAULTS["c_damp"]
        self.t_max = self.DEFAULTS["t_max"]
        self.kp1, self.kd1 = self.DEFAULTS["kp1"], self.DEFAULTS["kd1"]
        self.kp2, self.kd2 = self.DEFAULTS["kp2"], self.DEFAULTS["kd2"]

        # Heatmap color scales and axis limits (None = automatic)
        self.j_use_raw = True    # True: physical J_u, False: normalized J_u / J_u,min
        self.j_log_scale = True  # True: logarithmic color scale (LogNorm), False: linear
        self.j_vmin = None
        self.j_vmax = None
        self.r_vmin = None
        self.r_vmax = None
        self.heat_xlim = None
        self.heat_ylim = None

        # Initial position & velocity errors (Leader + Followers)
        self.e0_leader = 0.0
        self.v0_leader = 0.0
        self.e0_followers = np.array([0.0, 0.0, 0.0], dtype=float)
        self.v0_followers = np.array([1.0, 0.0, 0.0], dtype=float)

        # Interaction state
        self.graph_mode = "disturbance"  # "edge" (Topology) or "disturbance" (IC)
        self.dist_type = "pos"           # "pos" or "vel"
        self.active_sim = 1              # 1 (Red) or 2 (Black)
        self.selected_node = 1           # 0 = Leader (L), 1..N = Followers
        self.edge_src_node = None
        self.node_coords = {}
        self.cb1 = None
        self.cb2 = None

        self._build_ui()
        self._refresh_header_state()
        self.root.after(100, self.redraw_all)

    def _build_ui(self):
        # --- Top Control Bar ---
        vcmd_signed = (self.root.register(lambda s: self._validate_number(s, True)), "%P")
        vcmd_nonneg = (self.root.register(lambda s: self._validate_number(s, False)), "%P")
        ctrl = ttk.Frame(self.root, padding=(10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)
        style = ttk.Style()
        style.configure("TLabel", font=("Segoe UI", 11))
        style.configure("TButton", font=("Segoe UI", 10))
        # ======================================================================
        # Row 1: Simulation Parameters + Reset All
        # ======================================================================
        row1 = ttk.Frame(ctrl)
        row1.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(row1, text="Simulation parameters:", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(row1, text="Linear damping (c):").pack(side=tk.LEFT, padx=(0, 3))
        self.c_var = tk.DoubleVar(value=self.c_damp)
        c_spin = ttk.Entry(row1, textvariable=self.c_var, width=8,validate="key", validatecommand=vcmd_nonneg)
        c_spin.pack(side=tk.LEFT)
        ttk.Label(row1, text="[1/s]").pack(side=tk.LEFT, padx=(3, 14))

        ttk.Label(row1, text="Time delay (τ):").pack(side=tk.LEFT, padx=(0, 3))
        self.tau_var = tk.DoubleVar(value=self.tau)
        tau_spin = ttk.Entry(row1, textvariable=self.tau_var, width=8,validate="key", validatecommand=vcmd_nonneg)
        tau_spin.pack(side=tk.LEFT)
        ttk.Label(row1, text="[s]").pack(side=tk.LEFT, padx=(3, 14))

        ttk.Label(row1, text=f"Simulation time (T{_sub('sim')}):").pack(side=tk.LEFT, padx=(0, 3))
        self.tmax_var = tk.DoubleVar(value=self.t_max)
        tmax_spin = ttk.Entry(row1, textvariable=self.tmax_var, width=8,validate="key", validatecommand=vcmd_nonneg)
        tmax_spin.pack(side=tk.LEFT)
        ttk.Label(row1, text="[s]").pack(side=tk.LEFT, padx=(3, 10))

        for sp in (c_spin, tau_spin, tmax_spin):
            sp.bind("<Return>", lambda e: self._on_params_changed())
            sp.bind("<FocusOut>", lambda e: self._on_params_changed())

        ttk.Button(row1, text="Reset All", command=self._on_reset_all).pack(side=tk.RIGHT)

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=3)

        # ======================================================================
        # Row 2: Graph Settings (Topology <-> Initial Conditions) + Colored Info
        # ======================================================================
        row2 = ttk.Frame(ctrl)
        row2.pack(fill=tk.X, pady=(2, 0))

        ttk.Label(row2, text="Graph and Initial Conditions:", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        self.graph_toggle = LabeledToggle(
            row2,
            left_text="Topology",
            right_text="ICs",
            left_color=self.COL_TOPO,
            right_color=self.COL_IC,
            initial=(self.graph_mode == "disturbance"),
            command=self._on_graph_toggle,
        )
        self.graph_toggle.pack(side=tk.LEFT, padx=(0, 10))

        # Dynamic sub-frame for Topology mode
        self.topo_frame = ttk.Frame(row2)
        ttk.Separator(self.topo_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        ttk.Button(self.topo_frame, text="+ Follower", command=self._on_add_follower).pack(side=tk.LEFT, padx=2)
        ttk.Button(self.topo_frame, text="- Follower", command=self._on_remove_follower).pack(side=tk.LEFT, padx=2)

        # Dynamic sub-frame for Initial Conditions mode
        self.ic_frame = ttk.Frame(row2)
        ttk.Separator(self.ic_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.dist_toggle = LabeledToggle(
            self.ic_frame,
            left_text="Position e(0)",
            right_text="Velocity ė(0)",
            left_color=self.COL_IC,
            right_color=self.COL_IC,
            initial=(self.dist_type == "vel"),
            command=self._on_dist_toggle,
        )
        self.dist_toggle.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(self.ic_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.sel_node_lbl = ttk.Label(self.ic_frame, text="", font=("Segoe UI", 11, "bold"))
        self.sel_node_lbl.pack(side=tk.LEFT, padx=(0, 4))

        self.dist_entry_var = tk.StringVar(value="0")
        self.dist_entry = ttk.Entry(self.ic_frame, textvariable=self.dist_entry_var, width=8, validate="key", validatecommand=vcmd_signed)
        self.dist_entry.pack(side=tk.LEFT)
        self.dist_entry.bind("<Return>", lambda e: self._on_apply_disturbance())
        self.dist_entry.bind("<FocusOut>", lambda e: self._on_apply_disturbance())

        self.dist_unit_lbl = ttk.Label(self.ic_frame, text="[m]")
        self.dist_unit_lbl.pack(side=tk.LEFT, padx=(3, 10))

        ttk.Button(self.ic_frame, text="Erease All", command=self._on_zero_disturbances).pack(side=tk.LEFT, padx=2)

        self.graph_info_lbl = tk.Label(ctrl, text="", font=("Segoe UI", 10), anchor="w")
        self.graph_info_lbl.pack(fill=tk.X, pady=(1, 3))

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=3)

        # ======================================================================
        # Row 3: Gain Selection (Sim 1 <-> Sim 2) + Active Boxes + Colored Info
        # ======================================================================
        row3 = ttk.Frame(ctrl)
        row3.pack(fill=tk.X, pady=(2, 0))

        ttk.Label(row3, text="Gain selection:", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        self.sim_toggle = LabeledToggle(
            row3,
            left_text="Sim 1 ●",
            right_text="Sim 2 ■",
            left_color=self.COL_SIM1,
            right_color=self.COL_SIM2,
            initial=(self.active_sim == 2),
            command=self._on_sim_toggle,
        )
        self.sim_toggle.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(row3, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        self.kp_var = tk.StringVar(value=f"{self.kp1:g}")
        self.kd_var = tk.StringVar(value=f"{self.kd1:g}")

        kp_lbl_frame = ttk.Frame(row3)
        ttk.Label(kp_lbl_frame, text="Proportional gain (K").pack(side=tk.LEFT)
        ttk.Label(kp_lbl_frame, text="p", font=("Segoe UI", 7)).pack(side=tk.LEFT, pady=(4, 0))
        ttk.Label(kp_lbl_frame, text="):").pack(side=tk.LEFT)

        e_kp = ttk.Entry(row3, textvariable=self.kp_var, width=8, validate="key", validatecommand=vcmd_nonneg)
        e_kp.pack(side=tk.LEFT)
        ttk.Label(row3, text="[1/s²]").pack(side=tk.LEFT, padx=(3, 14))

        # True visual subscript for K_d (since Unicode has no subscript 'd')
        kd_lbl_frame = ttk.Frame(row3)
        kd_lbl_frame.pack(side=tk.LEFT, padx=(0, 3))
        ttk.Label(kd_lbl_frame, text="Derivative gain (K").pack(side=tk.LEFT)
        ttk.Label(kd_lbl_frame, text="d", font=("Segoe UI", 7)).pack(side=tk.LEFT, pady=(4, 0))
        ttk.Label(kd_lbl_frame, text="):").pack(side=tk.LEFT)

        e_kd = ttk.Entry(row3, textvariable=self.kd_var, width=8, validate="key", validatecommand=vcmd_signed)
        e_kd.pack(side=tk.LEFT)
        ttk.Label(row3, text="[1/s]").pack(side=tk.LEFT, padx=(3, 6))

        for entry in (e_kp, e_kd):
            entry.bind("<Return>", lambda e: self._on_apply_gains())
            entry.bind("<FocusOut>", lambda e: self._on_apply_gains())

        self.gain_info_lbl = tk.Label(ctrl, text="", font=("Segoe UI", 10), anchor="w")
        self.gain_info_lbl.pack(fill=tk.X, pady=(1, 2))

        # --- Scrollable Main Area ---
        container = ttk.Frame(self.root)
        container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.v_canvas = tk.Canvas(container, bg="white", highlightthickness=0)
        v_scroll = ttk.Scrollbar(container, orient=tk.VERTICAL, command=self.v_canvas.yview)
        h_scroll = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=self.v_canvas.xview)
        self.v_canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.v_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.inner_frame = ttk.Frame(self.v_canvas)
        self.canvas_window = self.v_canvas.create_window((0, 0), window=self.inner_frame, anchor="nw")

        self.inner_frame.bind("<Configure>", lambda e: self.v_canvas.configure(scrollregion=self.v_canvas.bbox("all")))
        self.root.bind_all("<MouseWheel>", lambda e: self.v_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        # --- Matplotlib Figure (6 rows: Topology | Maps | Errors | Velocities | Controls | Histograms; Col 0 = Sim 1, Col 1 = Sim 2) ---
        self.fig = plt.Figure(figsize=(14.2, 19.6), dpi=100)
        gs = self.fig.add_gridspec(
            6, 2,
            height_ratios=[0.85, 1.25, 0.90, 0.90, 0.90, 0.85],
            hspace=0.44, wspace=0.22,
            left=0.06, right=0.96, top=0.97, bottom=0.03
        )
        gs_maps = gs[1, :].subgridspec(1, 3, width_ratios=[1.1, 1.15, 1.15], wspace=0.30)

        self.ax_graph = self.fig.add_subplot(gs[0, :])
        self.ax_stab  = self.fig.add_subplot(gs_maps[0, 0])
        self.ax_heat1 = self.fig.add_subplot(gs_maps[0, 1])
        self.ax_heat2 = self.fig.add_subplot(gs_maps[0, 2])
        self.ax_e1,    self.ax_e2    = self.fig.add_subplot(gs[2, 0]), self.fig.add_subplot(gs[2, 1])
        self.ax_v1,    self.ax_v2    = self.fig.add_subplot(gs[3, 0]), self.fig.add_subplot(gs[3, 1])
        self.ax_u1,    self.ax_u2    = self.fig.add_subplot(gs[4, 0]), self.fig.add_subplot(gs[4, 1])
        self.ax_hist1, self.ax_hist2 = self.fig.add_subplot(gs[5, 0]), self.fig.add_subplot(gs[5, 1])

        self.ax_names = {
            self.ax_graph: "topology",
            self.ax_stab:  "stability_regions",
            self.ax_heat1: "control_effort_heatmap",
            self.ax_heat2: "string_stability_heatmap",
            self.ax_e1:    "tracking_error_1",
            self.ax_v1:    "velocity_error_1",
            self.ax_u1:    "control_acceleration_1",
            self.ax_e2:    "tracking_error_2",
            self.ax_v2:    "velocity_error_2",
            self.ax_u2:    "control_acceleration_2",
            self.ax_hist1: "control_effort_hist_1",
            self.ax_hist2: "control_effort_hist_2",
        }

        self.mpl_canvas = FigureCanvasTkAgg(self.fig, master=self.inner_frame)
        self.mpl_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.NONE, expand=False)

        toolbar_frame = ttk.Frame(self.root)
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        toolbar = NavigationToolbar2Tk(self.mpl_canvas, toolbar_frame)
        toolbar.update()

        self.fig.canvas.mpl_connect("button_press_event", self._on_mpl_click)

    # --- Header State & Info Text Sync ---
    def _node_label(self, idx):
        return "L" if idx == 0 else f"F{_sub(idx)}"

    def _refresh_header_state(self):
        self.topo_frame.pack_forget()
        self.ic_frame.pack_forget()

        if self.graph_mode == "edge":
            self.topo_frame.pack(side=tk.LEFT)
            if self.edge_src_node is None:
                msg = f"Left-click a source node (L or F{_sub('i')}), then left-click a target follower (F{_sub('j')}) to add or remove a directed link."
            else:
                src_lbl = self._node_label(self.edge_src_node)
                msg = f"Left-click a target follower (F{_sub('j')}) to add or remove the directed link from {src_lbl}."
            self.graph_info_lbl.config(text=msg, fg=self.COL_TOPO)
        else:
            self.ic_frame.pack(side=tk.LEFT)
            self._sync_selected_node_ui()
            if self.dist_type == "pos":
                msg = f"Click any node (L or F{_sub('i')}) on the graph, enter its initial position error e{_sub('i')}(0) [m], and press Enter."
            else:
                msg = f"Click any node (L or F{_sub('i')}) on the graph, enter its initial velocity error ė{_sub('i')}(0) [m/s], and press Enter."
            self.graph_info_lbl.config(text=msg, fg=self.COL_IC)

        self._sync_gain_entries()
        if self.active_sim == 1:
            g_msg = f"Type K{_sub('p')}, Kd (press Enter) or left-click on any stability/heatmap plot to place the red marker."
            self.gain_info_lbl.config(text=g_msg, fg=self.COL_SIM1)
        else:
            g_msg = f"Type K{_sub('p')}, Kd (press Enter) or left-click on any stability/heatmap plot to place the blue marker."
            self.gain_info_lbl.config(text=g_msg, fg=self.COL_SIM2)

    def _sync_selected_node_ui(self):
        idx = self.selected_node
        node_str = self._node_label(idx)
        sub_idx = _sub(idx)
        if self.dist_type == "pos":
            val = self.e0_leader if idx == 0 else self.e0_followers[idx - 1]
            self.sel_node_lbl.config(text=f"Selected: {node_str}  |  e{sub_idx}(0):")
            self.dist_unit_lbl.config(text="[m]")
        else:
            val = self.v0_leader if idx == 0 else self.v0_followers[idx - 1]
            self.sel_node_lbl.config(text=f"Selected: {node_str}  |  ė{sub_idx}(0):")
            self.dist_unit_lbl.config(text="[m/s]")
        self.dist_entry_var.set(f"{val:g}")

    def _sync_gain_entries(self):
        if self.active_sim == 1:
            self.kp_var.set(f"{self.kp1:g}")
            self.kd_var.set(f"{self.kd1:g}")
        else:
            self.kp_var.set(f"{self.kp2:g}")
            self.kd_var.set(f"{self.kd2:g}")

    # --- Export Helper (Right-click on any plot) ---
    def _export_axis_vector(self, ax):
        if self.cb1 is not None and ax == self.cb1.ax:
            ax = self.ax_heat1
        elif self.cb2 is not None and ax == self.cb2.ax:
            ax = self.ax_heat2

        if ax not in self.ax_names:
            return

        default_name = f"{self.ax_names[ax]}.pdf"
        filepath = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export Plot",
            initialfile=default_name,
            defaultextension=".pdf",
            filetypes=[
                ("PDF Vector (*.pdf)", "*.pdf"),
                ("SVG Vector (*.svg)", "*.svg"),
                ("EPS Vector (*.eps)", "*.eps"),
                ("PNG Raster (*.png)", "*.png"),
            ],
        )
        if not filepath:
            return

        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        bbox = ax.get_tightbbox(renderer)

        if ax == self.ax_heat1 and self.cb1 is not None:
            bbox = Bbox.union([bbox, self.cb1.ax.get_tightbbox(renderer)])
        elif ax == self.ax_heat2 and self.cb2 is not None:
            bbox = Bbox.union([bbox, self.cb2.ax.get_tightbbox(renderer)])

        bbox_inches = bbox.transformed(self.fig.dpi_scale_trans.inverted()).expanded(1.04, 1.06)
        self.fig.savefig(filepath, bbox_inches=bbox_inches, dpi=300)

    # --- Event Handlers ---
    def _on_reset_all(self):
        self.Lf = generate_default_chain_Lf(self.DEFAULTS["N"])
        self.tau = self.DEFAULTS["tau"]
        self.c_damp = self.DEFAULTS["c_damp"]
        self.t_max = self.DEFAULTS["t_max"]
        self.tau_var.set(self.tau)
        self.c_var.set(self.c_damp)
        self.tmax_var.set(self.t_max)
        self.kp1, self.kd1 = self.DEFAULTS["kp1"], self.DEFAULTS["kd1"]
        self.kp2, self.kd2 = self.DEFAULTS["kp2"], self.DEFAULTS["kd2"]

        self.j_use_raw = True
        self.j_log_scale = True
        self.j_vmin = None
        self.j_vmax = None
        self.r_vmin = None
        self.r_vmax = None
        self.heat_xlim = None
        self.heat_ylim = None

        self.e0_leader = 0.0
        self.v0_leader = 0.0
        self.e0_followers = np.array([0.0, 0.0, 0.0], dtype=float)
        self.v0_followers = np.array([1.0, 0.0, 0.0], dtype=float)

        self.graph_mode = "disturbance"
        self.dist_type = "pos"
        self.active_sim = 1
        self.selected_node = 1
        self.edge_src_node = None

        self.graph_toggle.set(True, trigger=False)
        self.dist_toggle.set(False, trigger=False)
        self.sim_toggle.set(False, trigger=False)
        self._refresh_header_state()
        self.redraw_all()

    def _on_graph_toggle(self, is_ic):
        self.graph_mode = "disturbance" if is_ic else "edge"
        self.edge_src_node = None
        self._refresh_header_state()
        self.draw_graph_only()
        self.mpl_canvas.draw()

    def _on_dist_toggle(self, is_vel):
        self.dist_type = "vel" if is_vel else "pos"
        self._refresh_header_state()

    def _on_sim_toggle(self, is_sim2):
        self.active_sim = 2 if is_sim2 else 1
        self._refresh_header_state()

    def _on_add_follower(self):
        N = self.Lf.shape[0]
        if N >= 10:
            return
        Lf_new = np.zeros((N + 1, N + 1))
        Lf_new[:N, :N] = self.Lf
        Lf_new[N, N - 1], Lf_new[N, N] = -1.0, 1.0
        self.Lf = Lf_new
        self.e0_followers = np.append(self.e0_followers, 0.0)
        self.v0_followers = np.append(self.v0_followers, 0.0)
        self.redraw_all()

    def _on_remove_follower(self):
        N = self.Lf.shape[0]
        if N <= 2:
            return
        Lf_new = self.Lf[:N - 1, :N - 1].copy()
        for i in range(N - 1):
            w = -self.Lf[i, N - 1] if self.Lf[i, N - 1] < 0 else 0.0
            Lf_new[i, i] -= w
        self.Lf = Lf_new
        self.e0_followers = self.e0_followers[:N - 1]
        self.v0_followers = self.v0_followers[:N - 1]
        self.selected_node = min(self.selected_node, N - 1)
        if self.edge_src_node is not None and self.edge_src_node > N - 1:
            self.edge_src_node = None
        self._refresh_header_state()
        self.redraw_all()

    def _on_params_changed(self):
        try:
            new_c = max(0.0, float(self.c_var.get()))
            new_tau = max(1e-6, float(self.tau_var.get()))
            new_tmax = max(0.05, float(self.tmax_var.get()))
            if (
                abs(new_c - self.c_damp) < 1e-12
                and abs(new_tau - self.tau) < 1e-12
                and abs(new_tmax - self.t_max) < 1e-12
            ):
                return
            self.c_damp, self.tau, self.t_max = new_c, new_tau, new_tmax
            self.redraw_all()
        except (ValueError, tk.TclError):
            pass

    def _on_apply_gains(self):
        try:
            new_kp = max(0.0, float(self.kp_var.get().replace(",", ".")))
            new_kd = float(self.kd_var.get().replace(",", "."))
            if self.active_sim == 1:
                if abs(new_kp - self.kp1) < 1e-12 and abs(new_kd - self.kd1) < 1e-12:
                    return
                self.kp1, self.kd1 = new_kp, new_kd
            else:
                if abs(new_kp - self.kp2) < 1e-12 and abs(new_kd - self.kd2) < 1e-12:
                    return
                self.kp2, self.kd2 = new_kp, new_kd
            self._sync_gain_entries()
            self.redraw_all()
        except ValueError:
            self._sync_gain_entries()

    def _on_apply_disturbance(self):
        try:
            val = float(self.dist_entry_var.get().replace(",", "."))
            idx = self.selected_node
            if self.dist_type == "pos":
                old = self.e0_leader if idx == 0 else self.e0_followers[idx - 1]
                if abs(val - old) < 1e-12:
                    return
                if idx == 0:
                    self.e0_leader = val
                else:
                    self.e0_followers[idx - 1] = val
            else:
                old = self.v0_leader if idx == 0 else self.v0_followers[idx - 1]
                if abs(val - old) < 1e-12:
                    return
                if idx == 0:
                    self.v0_leader = val
                else:
                    self.v0_followers[idx - 1] = val
            self._sync_selected_node_ui()
            self.redraw_all()
        except ValueError:
            self._sync_selected_node_ui()

    def _on_zero_disturbances(self):
        self.e0_leader = 0.0
        self.v0_leader = 0.0
        self.e0_followers[:] = 0.0
        self.v0_followers[:] = 0.0
        self._sync_selected_node_ui()
        self.redraw_all()

    def _on_mpl_click(self, event):
        if event.inaxes is None:
            return
        if event.button == 3:
            self._export_axis_vector(event.inaxes)
            return
        if event.button != 1:
            return

        if event.inaxes == self.ax_graph:
            click_pt = np.array([event.xdata, event.ydata])
            hit, min_d = None, np.inf
            for idx, pos in self.node_coords.items():
                d = np.linalg.norm(click_pt - pos)
                if d < min_d:
                    min_d, hit = d, idx
            if min_d < 0.42 and hit is not None:
                if self.graph_mode == "disturbance":
                    self.selected_node = hit
                    self._sync_selected_node_ui()
                    self.draw_graph_only()
                    self.mpl_canvas.draw()
                else:
                    if self.edge_src_node is None:
                        self.edge_src_node = hit
                        self._refresh_header_state()
                        self.draw_graph_only()
                        self.mpl_canvas.draw()
                    else:
                        src, dst = self.edge_src_node, hit
                        self.edge_src_node = None
                        self._refresh_header_state()
                        if src != dst and dst != 0:
                            self.Lf = toggle_directed_edge(self.Lf, src, dst)
                            self.redraw_all()
                        else:
                            self.draw_graph_only()
                            self.mpl_canvas.draw()
        elif event.inaxes in (self.ax_stab, self.ax_heat1, self.ax_heat2):
            kp_c = round(max(0.0, float(event.xdata)), 3)
            kd_c = round(float(event.ydata), 3)
            if self.active_sim == 1:
                self.kp1, self.kd1 = kp_c, kd_c
            else:
                self.kp2, self.kd2 = kp_c, kd_c
            self._sync_gain_entries()
            self.redraw_all()

    # --- Drawing Methods ---
    def draw_graph_only(self):
        ax = self.ax_graph
        ax.clear()
        N = self.Lf.shape[0]
        follower_colors = get_follower_blues(N)
        p_weights = np.round(np.sum(self.Lf, axis=1), 4)

        spacing = 1.6
        self.node_coords = {i: np.array([spacing * i, 0.0]) for i in range(N + 1)}
        node_size = 1150
        shrink_val = np.sqrt(node_size) * 0.56

        # Pinning edges (L -> F_i)
        for i in range(N):
            if p_weights[i] > 1e-4:
                rad = 0.0 if i == 0 else -min(0.45, 0.16 + 0.055 * (i + 1))
                ax.annotate(
                    "", xy=self.node_coords[i + 1], xytext=self.node_coords[0],
                    arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.32",
                                    color="#d62728", lw=2.0, ls="--",
                                    shrinkA=shrink_val, shrinkB=shrink_val,
                                    connectionstyle=f"arc3,rad={rad}")
                )

        # Follower-to-follower edges (F_j -> F_i)
        for i in range(N):
            for j in range(N):
                if i != j and self.Lf[i, j] < -1e-4:
                    u, v = j + 1, i + 1
                    dist = abs(v - u)
                    has_rev = (self.Lf[j, i] < -1e-4)
                    if v > u:
                        rad = 0.0 if (dist == 1 and not has_rev) else (-0.22 if dist == 1 else -min(0.45, 0.16 + 0.055 * dist))
                    else:
                        rad = -min(0.45, 0.22 + 0.055 * dist)
                    ax.annotate(
                        "", xy=self.node_coords[v], xytext=self.node_coords[u],
                        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.32",
                                        color="#1f77b4", lw=2.0,
                                        shrinkA=shrink_val, shrinkB=shrink_val,
                                        connectionstyle=f"arc3,rad={rad}")
                    )

        total_span = spacing * N
        y_bound = max(0.85, 0.20 * total_span)

        for idx, pos in self.node_coords.items():
            if idx == 0:
                c_face, c_edge, txt_col, lbl = "#ffcccc", "#c92a2a", "black", "L"
                e_val, v_val = self.e0_leader, self.v0_leader
            else:
                c_face = follower_colors[idx - 1]
                c_edge = "#08306b"
                lum = 0.299 * c_face[0] + 0.587 * c_face[1] + 0.114 * c_face[2]
                txt_col = "white" if lum < 0.58 else "black"
                lbl = f"F{idx}"
                e_val, v_val = self.e0_followers[idx - 1], self.v0_followers[idx - 1]

            lw = 2.2
            if self.graph_mode == "disturbance" and idx == self.selected_node:
                c_edge, lw = "#ff922b", 4.2
            elif self.graph_mode == "edge" and idx == self.edge_src_node:
                c_edge, lw = self.COL_TOPO, 4.2

            ax.scatter(pos[0], pos[1], s=node_size, color=c_face, edgecolors=c_edge, linewidths=lw, zorder=5)
            ax.text(pos[0], pos[1], lbl, fontsize=11, fontweight="bold", color=txt_col, ha="center", va="center", zorder=6)

            tags = []
            if abs(e_val) > 1e-12:
                tags.append(f"e={e_val:g}")
            if abs(v_val) > 1e-12:
                tags.append(f"ė={v_val:g}")
            if tags:
                ax.text(
                    pos[0], -0.42 * y_bound, "\n".join(tags),
                    fontsize=8.2, fontweight="bold", color=self.COL_IC,
                    ha="center", va="top", zorder=6
                )

        ax.plot([], [], color="#d62728", ls="--", lw=2.0, label=r"$p_i \in \mathbf{P}$")
        ax.plot([], [], color="#1f77b4", ls="-", lw=2.0, label=r"$a_{ij} \in \mathbf{A}$")
        ax.legend(loc="upper right", fontsize=9, framealpha=0.92)

        ax.set_xlim(-0.85, total_span + 0.85)
        ax.set_ylim(-y_bound, y_bound)
        ax.set_title(r"Topology ($\mathbf{L}_f = \mathbf{L} + \mathbf{P}$)", fontsize=11, fontweight="bold")
        ax.axis("off")

    def redraw_all(self):
        N = self.Lf.shape[0]
        follower_colors = get_follower_blues(N)
        eigs = sorted(np.round(np.linalg.eigvals(self.Lf), 5), key=lambda x: (np.real(x), np.imag(x)))

        # Effective initial tracking error & velocity error vectors (leader shift applies to all followers)
        e0_eff = self.e0_followers + self.e0_leader
        v0_eff = self.v0_followers + self.v0_leader

        for cb in (self.cb1, self.cb2):
            if cb is not None:
                try:
                    cb.remove()
                except Exception:
                    pass
        self.cb1, self.cb2 = None, None

        for ax in (self.ax_stab, self.ax_heat1, self.ax_heat2, self.ax_e1, self.ax_v1, self.ax_u1, self.ax_e2, self.ax_v2, self.ax_u2, self.ax_hist1, self.ax_hist2):
            ax.clear()

        # Top Row: Interactive Graph
        self.draw_graph_only()

        # 1. Time-domain simulations (Sim 1 & Sim 2)
        t1, e1, v1, u1, Ju1, Ju1_sat, R1, edge1, div1 = simulate_single_rk4_damped(
            self.Lf, self.tau, self.c_damp, self.kp1, self.kd1, self.t_max, e0_eff, v0_eff
        )
        t2, e2, v2, u2, Ju2, Ju2_sat, R2, edge2, div2 = simulate_single_rk4_damped(
            self.Lf, self.tau, self.c_damp, self.kp2, self.kd2, self.t_max, e0_eff, v0_eff
        )

        # 2. Full D-Decomposition Curves
        polygons, all_curves = [], []
        global_max_kp = max(self.kp1, self.kp2, 1e-3)
        global_max_kd = max(self.kd1, self.kd2, 1e-3)
        global_min_kd = min(0.0, self.kd1, self.kd2)

        inter_max_kp, inter_max_kd, inter_min_kd = np.inf, np.inf, -np.inf

        for eig in eigs:
            kp_poly, kd_poly, kp_seg, kd_seg, area = compute_crb_curve_damped(eig, self.tau, self.c_damp)
            all_curves.append((eig, kp_poly, kd_poly, kp_seg, kd_seg, area))
            if len(kp_poly) > 3 and area > 0:
                polygons.append(np.column_stack((kp_poly, kd_poly)))
                global_max_kp = max(global_max_kp, float(np.max(kp_poly)))
                global_max_kd = max(global_max_kd, float(np.max(kd_poly)))
                global_min_kd = min(global_min_kd, float(np.min(kd_poly)))
                inter_max_kp = min(inter_max_kp, float(np.max(kp_poly)))
                inter_max_kd = min(inter_max_kd, float(np.max(kd_poly)))
                inter_min_kd = max(inter_min_kd, float(np.min(kd_poly)))

        # Plot 1: D-Decomposition Stability Map
        eig_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
        for idx, (eig, kp_poly, kd_poly, kp_seg, kd_seg, area) in enumerate(all_curves):
            col = eig_colors[idx % len(eig_colors)]
            if len(kp_poly) > 3 and area > 0:
                a, b = np.real(eig), np.imag(eig)
                lbl = rf"$\lambda_{{{idx+1}}}={a:.2f}$" if abs(b) < 1e-4 else rf"$\lambda_{{{idx+1}}}={a:.2f}{'+' if b > 0 else '-'}{abs(b):.2f}j$"
                self.ax_stab.plot(kp_seg, kd_seg, color=col, lw=2.0, label=lbl)
                self.ax_stab.fill(kp_poly, kd_poly, color=col, alpha=0.16)

        self.ax_stab.axvline(0.0, color="purple", lw=1.8, label=r"RRB ($K_\mathrm{p}=0$)")
        self.ax_stab.axhline(0.0, color="gray", lw=0.9, ls=":")
        self.ax_stab.plot(
            self.kp1, self.kd1, "o", ms=8, color="#d62728", mec="black",
            label=rf"Sim 1 (${self.kp1:g},{self.kd1:g}$)"
        )
        self.ax_stab.plot(
            self.kp2, self.kd2, "s", ms=8, color="#0011FF", mec="white",
            label=rf"Sim 2 (${self.kp2:g},{self.kd2:g}$)"
        )

        kd_span = max(0.5, global_max_kd - global_min_kd)
        self.ax_stab.set_xlim(-0.06 * global_max_kp, global_max_kp * 1.12)
        self.ax_stab.set_ylim(global_min_kd - 0.10 * kd_span, global_max_kd + 0.12 * kd_span)
        self.ax_stab.set_title(rf"Stability Regions ($c={self.c_damp:g},\,\tau={self.tau:g}$)", fontsize=10.5, fontweight="bold")
        self.ax_stab.set_xlabel(r"$K_\mathrm{p}$ [$\mathrm{s}^{-2}$]", fontsize=10)
        self.ax_stab.set_ylabel(r"$K_\mathrm{d}$ [$\mathrm{s}^{-1}$]", fontsize=10)
        self.ax_stab.grid(True, ls="--", alpha=0.55)
        self.ax_stab.legend(loc="upper right", fontsize=7.8, framealpha=0.9)

        # Plots 2 & 3: Global Stability Region S_global Heatmaps
        if len(polygons) == N and not np.isinf(inter_max_kp) and inter_max_kd > inter_min_kd:
            kp_lin = np.linspace(0.01 * inter_max_kp, 0.995 * inter_max_kp, 48)
            kd_lin = np.linspace(
                inter_min_kd + 0.01 * (inter_max_kd - inter_min_kd),
                inter_max_kd - 0.01 * (inter_max_kd - inter_min_kd),
                48
            )
            KP_g, KD_g = np.meshgrid(kp_lin, kd_lin)
            grid_pts = np.column_stack((KP_g.ravel(), KD_g.ravel()))

            inside = np.ones(len(grid_pts), dtype=bool)
            for poly in polygons:
                inside &= Path(poly).contains_points(grid_pts, radius=-1e-9 * inter_max_kp)

            stable_pts = grid_pts[inside]
            if len(stable_pts) >= 8:
                kp_st, kd_st = stable_pts[:, 0], stable_pts[:, 1]
                J_raw, r_vals = evaluate_grid_dimless_damped_rk4(
                    self.Lf, kp_st, kd_st, self.tau, self.c_damp, self.t_max, e0_eff, v0_eff
                )
                valid = np.isfinite(J_raw) & (J_raw > 0) & np.isfinite(r_vals)
                kp_st, kd_st, J_raw, r_vals = kp_st[valid], kd_st[valid], J_raw[valid], r_vals[valid]

                if len(J_raw) >= 6:
                    opt_u_idx = int(np.argmin(J_raw))
                    kp_opt_u, kd_opt_u, J_min_raw = kp_st[opt_u_idx], kd_st[opt_u_idx], J_raw[opt_u_idx]

                    if self.j_use_raw:
                        j_base = J_raw
                        j_lo = float(np.min(j_base)) if self.j_vmin is None else float(self.j_vmin)
                        j_hi = max(j_lo + 1e-6, float(np.percentile(j_base, 92))) if self.j_vmax is None else float(self.j_vmax)
                        j_cb_lbl = r"$J_u$ [$\mathrm{m}^2/\mathrm{s}^3$]"
                        j_title_top = r"Control Effort $J_u$"
                    else:
                        j_base = J_raw / J_min_raw
                        j_lo = 1.0 if self.j_vmin is None else float(self.j_vmin)
                        j_hi = max(j_lo + 0.01, float(np.percentile(j_base, 92))) if self.j_vmax is None else float(self.j_vmax)
                        j_cb_lbl = r"$\hat{J}_u$"
                        j_title_top = r"Control Effort $\hat{J}_u$"
                    J_plot = np.clip(j_base, j_lo, j_hi)

                    opt_r_idx = int(np.argmin(r_vals))
                    kp_opt_r, kd_opt_r, r_min_val = kp_st[opt_r_idx], kd_st[opt_r_idx], r_vals[opt_r_idx]
                    vmin_r = min(0.5, float(np.nanmin(r_vals))) if self.r_vmin is None else float(self.r_vmin)
                    vmax_r = max(1.5, min(3.0, float(np.nanmax(r_vals)))) if self.r_vmax is None else float(self.r_vmax)
                    vmin_r = min(0.95, vmin_r)
                    vmax_r = max(1.05, vmax_r)
                    r_clip = np.clip(r_vals, vmin_r, vmax_r)

                    triang = tri.Triangulation(kp_st, kd_st)
                    tc = np.column_stack((np.mean(kp_st[triang.triangles], axis=1), np.mean(kd_st[triang.triangles], axis=1)))
                    tv = np.ones(len(tc), dtype=bool)
                    for poly in polygons:
                        tv &= Path(poly).contains_points(tc)
                    triang.set_mask(~tv)

                    kp_st_max = float(np.max(kp_st))
                    kd_st_min = float(np.min(kd_st))
                    kd_st_max = float(np.max(kd_st))
                    kd_st_span = max(0.3, kd_st_max - kd_st_min)
                    xlim_h = self.heat_xlim if self.heat_xlim is not None else (-0.04 * kp_st_max, kp_st_max * 1.10)
                    ylim_h = self.heat_ylim if self.heat_ylim is not None else (kd_st_min - 0.08 * kd_st_span, kd_st_max + 0.12 * kd_st_span)

                    # Plot 2: Control Effort Heatmap
                    for _, _, _, kp_seg, kd_seg, _ in all_curves:
                        self.ax_heat1.plot(kp_seg, kd_seg, color="black", lw=1.3, alpha=0.75)
                    if self.j_log_scale:
                        j_lo_safe = max(1e-6, j_lo)
                        j_hi_safe = max(j_lo_safe * 1.1, j_hi)
                        J_plot = np.clip(j_base, j_lo_safe, j_hi_safe)
                        j_norm = LogNorm(vmin=j_lo_safe, vmax=j_hi_safe)
                        j_levels = np.geomspace(j_lo_safe, j_hi_safe, 7)
                    else:
                        j_norm = Normalize(vmin=j_lo, vmax=j_hi)
                        j_levels = np.linspace(j_lo, j_hi, 7)

                    tpc1 = self.ax_heat1.tripcolor(
                        triang, J_plot, shading="gouraud", cmap="viridis",
                        norm=j_norm, zorder=4
                    )
                    if np.nanmax(J_plot) > np.nanmin(J_plot):
                        self.ax_heat1.tricontour(
                            triang, J_plot, levels=j_levels,
                            colors="white", linewidths=0.5, alpha=0.5, zorder=5
                        )
                    self.ax_heat1.axvline(0.0, color="purple", lw=1.4)
                    self.ax_heat1.axhline(0.0, color="gray", lw=0.8, ls=":")
                    self.ax_heat1.plot(kp_opt_u, kd_opt_u, "*", ms=13, color="#ffd43b", mec="black",
                                       label=rf"Min: ({kp_opt_u:.2f}, {kd_opt_u:.2f})", zorder=12)
                    lbl_j1 = rf"Sim 1: {Ju1:.3g}" if (not div1 and np.isfinite(Ju1)) else "Sim 1: UNSTABLE"
                    lbl_j2 = rf"Sim 2: {Ju2:.3g}" if (not div2 and np.isfinite(Ju2)) else "Sim 2: UNSTABLE"
                    self.ax_heat1.plot(self.kp1, self.kd1, "o", ms=7.5, color="#d62728", mec="white", label=lbl_j1, zorder=11)
                    self.ax_heat1.plot(self.kp2, self.kd2, "s", ms=7.5, color="#0011FF", mec="white", label=lbl_j2, zorder=11)
                    self.cb1 = self.fig.colorbar(tpc1, ax=self.ax_heat1, pad=0.02, extend="max")
                    self.cb1.set_label(j_cb_lbl, fontsize=9.5)
                    self.cb1.ax.tick_params(labelsize=8.5)
                    self.ax_heat1.set_xlim(*xlim_h)
                    self.ax_heat1.set_ylim(*ylim_h)
                    self.ax_heat1.set_title(j_title_top, fontsize=10.5, fontweight="bold")
                    self.ax_heat1.set_xlabel(r"$K_\mathrm{p}$ [$\mathrm{s}^{-2}$]", fontsize=10)
                    self.ax_heat1.set_ylabel(r"$K_\mathrm{d}$ [$\mathrm{s}^{-1}$]", fontsize=10)
                    self.ax_heat1.grid(True, ls=":", alpha=0.55)
                    self.ax_heat1.legend(loc="upper right", fontsize=7.8)

                    # Plot 3: String Stability Peak Ratio (All Directed Edges)
                    for _, _, _, kp_seg, kd_seg, _ in all_curves:
                        self.ax_heat2.plot(kp_seg, kd_seg, color="black", lw=1.3, alpha=0.75)
                    norm_r = TwoSlopeNorm(vmin=vmin_r, vcenter=1.0, vmax=vmax_r)
                    tpc2 = self.ax_heat2.tripcolor(triang, r_clip, shading="gouraud", cmap="RdBu_r", norm=norm_r, zorder=4)
                    if np.nanmin(r_clip) < 0.995 and np.nanmax(r_clip) > 1.005:
                        self.ax_heat2.tricontour(triang, r_clip, levels=[1.0], colors="black", linewidths=1.8, linestyles="--", zorder=6)
                    self.ax_heat2.axvline(0.0, color="purple", lw=1.4)
                    self.ax_heat2.axhline(0.0, color="gray", lw=0.8, ls=":")
                    self.ax_heat2.plot(kp_opt_r, kd_opt_r, "*", ms=13, color="#00f5d4", mec="black",
                                       label=rf"Min: ({kp_opt_r:.2f}, {kd_opt_r:.2f})", zorder=12)
                    lbl_r1 = rf"Sim 1: {R1:.2f}" if (not div1 and np.isfinite(R1)) else "Sim 1: UNSTABLE"
                    lbl_r2 = rf"Sim 2: {R2:.2f}" if (not div2 and np.isfinite(R2)) else "Sim 2: UNSTABLE"
                    self.ax_heat2.plot(self.kp1, self.kd1, "o", ms=7.5, color="#d62728", mec="white", label=lbl_r1, zorder=11)
                    self.ax_heat2.plot(self.kp2, self.kd2, "s", ms=7.5, color="#0011FF", mec="white", label=lbl_r2, zorder=11)
                    self.cb2 = self.fig.colorbar(tpc2, ax=self.ax_heat2, pad=0.02, extend="max")
                    self.cb2.set_label(r"$R_{\mathrm{peak}}$", fontsize=9.5)
                    self.cb2.ax.tick_params(labelsize=8.5)
                    self.ax_heat2.set_xlim(*xlim_h)
                    self.ax_heat2.set_ylim(*ylim_h)
                    self.ax_heat2.set_title(r"String Stability $R_{\mathrm{peak}}$ (All Edges)", fontsize=10.5, fontweight="bold")
                    self.ax_heat2.set_xlabel(r"$K_\mathrm{p}$ [$\mathrm{s}^{-2}$]", fontsize=10)
                    self.ax_heat2.set_ylabel(r"$K_\mathrm{d}$ [$\mathrm{s}^{-1}$]", fontsize=10)
                    self.ax_heat2.grid(True, ls=":", alpha=0.55)
                    self.ax_heat2.legend(loc="upper right", fontsize=7.8)
        else:
            for ax_h in (self.ax_heat1, self.ax_heat2):
                ax_h.text(0.5, 0.5, r"No closed $\mathcal{S}_{\mathrm{global}}$", ha="center", va="center")
                ax_h.axis("off")

        # Time-Domain Responses (Col 0 = Sim 1, Col 1 = Sim 2; Rows: Error -> Velocity -> Control)
        def plot_sim_col(ax_e, ax_v, ax_u, t, e_m, v_m, u_m, sim_idx, is_div):
            for i in range(N):
                ax_e.plot(t, e_m[:, i], color=follower_colors[i], lw=1.9, label=rf"$F_{{{i+1}}}$", zorder=5 + N - i)
                ax_v.plot(t, v_m[:, i], color=follower_colors[i], lw=1.9, label=rf"$F_{{{i+1}}}$", zorder=5 + N - i)
                ax_u.plot(t, u_m[:, i], color=follower_colors[i], lw=1.9, label=rf"$F_{{{i+1}}}$", zorder=5 + N - i)

            for ax_t in (ax_e, ax_v, ax_u):
                ax_t.axhline(0.0, color="black", lw=0.8, ls=":")
                ax_t.set_xlabel(r"$t$ [s]", fontsize=10)
                ax_t.grid(True, ls="--", alpha=0.55)
                ax_t.legend(loc="upper right", fontsize=8, ncol=min(N, 5))

            title_col = "#c92a2a" if is_div else "black"
            ax_e.set_title(f"Sim {sim_idx}: Tracking Error", fontsize=10.2, fontweight="bold", color=title_col)
            ax_v.set_title(f"Sim {sim_idx}: Velocity Error", fontsize=10.2, fontweight="bold", color=title_col)
            ax_u.set_title(f"Sim {sim_idx}: Control Acceleration", fontsize=10.2, fontweight="bold", color=title_col)

            ax_e.set_ylabel(r"$e_i(t)$ [m]", fontsize=10)
            ax_v.set_ylabel(r"$\dot{e}_i(t)$ [m/s]", fontsize=10)
            ax_u.set_ylabel(r"$u_i(t)$ [$\mathrm{m}/\mathrm{s}^2$]", fontsize=10)

        plot_sim_col(self.ax_e1, self.ax_v1, self.ax_u1, t1, e1, v1, u1, 1, div1)
        plot_sim_col(self.ax_e2, self.ax_v2, self.ax_u2, t2, e2, v2, u2, 2, div2)

        # Bottom Row: Separate Control Effort Histograms (Sim 1 & Sim 2)
        def plot_effort_hist(ax_h, Ju_sat, sim_idx, is_div):
            x = np.arange(N)
            sat_labels = [rf"$F_{{{i+1}}}$" for i in range(N)]
            title_col = "#c92a2a" if is_div else "black"
            if is_div:
                ax_h.text(
                    0.5, 0.5, "UNSTABLE", ha="center", va="center",
                    color="#c92a2a", fontsize=11, fontweight="bold", transform=ax_h.transAxes
                )
            else:
                vals = np.where(np.isnan(Ju_sat), 0.0, Ju_sat)
                bars = ax_h.bar(x, vals, width=0.55, color=follower_colors, edgecolor="black", lw=1.0)
                for b in bars:
                    h = b.get_height()
                    ax_h.text(b.get_x() + b.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
                ax_h.margins(y=0.18)

            ax_h.set_title(f"Sim {sim_idx}: Control Effort", fontsize=10.2, fontweight="bold", color=title_col)
            ax_h.set_xticks(x)
            ax_h.set_xticklabels(sat_labels, fontsize=9.5)
            ax_h.set_ylabel(r"$J_{u,i}$ [$\mathrm{m}^2/\mathrm{s}^3$]", fontsize=10)
            ax_h.grid(True, axis="y", ls="--", alpha=0.55)

        plot_effort_hist(self.ax_hist1, Ju1_sat, 1, div1)
        plot_effort_hist(self.ax_hist2, Ju2_sat, 2, div2)

        for ax_num in (self.ax_stab, self.ax_heat1, self.ax_heat2, self.ax_e1, self.ax_v1, self.ax_u1, self.ax_e2, self.ax_v2, self.ax_u2, self.ax_hist1, self.ax_hist2):
            ax_num.tick_params(axis="both", labelsize=9)

        self.mpl_canvas.draw()
        self.v_canvas.configure(scrollregion=self.v_canvas.bbox("all"))


if __name__ == "__main__":
    root = tk.Tk()
    app = SatelliteFormationSimulatorApp(root)
    root.mainloop()
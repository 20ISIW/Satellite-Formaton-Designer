# Satellite Formation Designer Tool

An interactive Python simulation and network topology design tool for analyzing **time-delayed proportional–derivative (PD) consensus control** and **string stability and control effort** in Low Earth Orbit satellite formations. Developed as part of a BSc thesis (Delay-Induced Instabilities of Satellite Formations).

## Features

* **Interactive Topology Editor:** Add or remove follower satellites between 2 and 10 and toggle directed inter-satellite or leader-pinning links directly on the graph.

* **Mapping Asymmptotic stability:** Computes and plots the exact stability boundaries for every eigenvalue ($\lambda_i$ of $\mathbf{L}_f$), to  identifying the global stability region.

* **Performance Heatmaps:** Evaluates the **Control Effort (**$J_\mathrm{u}$**) and the String Stability Peak Ratio (**$R_{\mathrm{peak}}$**) on** entire stable region in order to visualize the effects

* **Side-by-Side Time-Domain Comparison:** Compare two gain pairs simultaneously  across tracking error $e_i(t)$, velocity error $\dot{e}_i(t)$, control acceleration $u_i(t)$, and per-satellite control effort $J_{\mathrm{u},i}$ histograms.

*  **Export figures:** Right-click any plot to immediately export it as a high-resolution `.pdf`, `.svg`, `.eps`, or `.png` file.

## Installation

### Option 1: Standalone Windows Application (No Python Required)

1. Go to the [**Releases**](../../releases) page of this repository.

2. Download `SatelliteFormationDesignerTool.exe` from latest release.

3. Launch the GUI.

### Option 2: Run from Python Source

Requires **Python 3.9+** with `tkinter` (included in standard Windows/macOS Python installers).

```
git clone https://https://github.com/20ISIW/Satellite-Formaton-Designer.git
cd Satellite-Formaton-Designer
pip install -r requirements.txt
python SatelliteFormationDesignerTool.py
```

## Step by step guide

1. **Simulation Parameters (Top Row):**

   * Set the viscous damping coefficient $c$ $[\mathrm{s}^{-1}]$, uniform communication time delay $\tau$ $[\mathrm{s}]$, and simulation horizon $T_{\mathrm{sim}}$ $[\mathrm{s}]$. Press **Enter** to update.

2. **Graph and Initial Conditions (Middle Row):**

   * **Topology Mode:** Use `+ Follower` / `- Follower` buttons add or removefollower satellites. Left-click a source node, then a follower  to add or remove a directed communication link.

   * **Setting Initial Conditions (ICs):** Toggle between initial position error $e_i(0)$ $[\mathrm{m}]$ and initial velocity error $\dot{e}_i(0)$ $[\mathrm{m/s}]$. Click any node on the graph, enter the disturbance value, and press **Enter**.

3. **Gain Selection (Bottom Row):**

   * Toggle to select the simulation’s gain pair.

   * Type exact $(K_{\mathrm{p}}, K_{\mathrm{d}})$ values manually and press **Enter**, or **left-click directly** anywhere on the Stability Regions or Heatmap plots to place the active marker and run the simulation.

4. **Exporting Plots:**

   * **Right-click** on any subplot (including heatmaps with their colorbars) to save that figure.

## Numerical Computation

For any configured topology, the tool constructs the pinned Laplacian $\mathbf{L}_f = \mathbf{L} + \mathbf{P}$, computes its eigenvalues $\lambda_i$, and runs the following calculations (further information can be found in my thesis):

* Stability Boundaries: For each eigenvalue $\lambda_i$, the Complex Root Boundary (CRB) is swept parametrically over $\theta = \omega\tau \in (0, \pi]$ (with $3000$ points) and closed along the Real Root Boundary ($K_{\mathrm{p}} = 0$) to form each modal D curves. Their intersection defines $\mathcal{S}_{\mathrm{global}}$.

* Time-Domain DDE Integration: The closed-loop delay differential equation $\ddot{\mathbf{e}}(t) + C\,\dot{\mathbf{e}}(t) + K_{\mathrm{d}}\mathbf{L}_f\dot{\mathbf{e}}(t - \tau) + K_{\mathrm{p}}\mathbf{L}_f\mathbf{e}(t - \tau) = \mathbf{0}$ is integrated using a fixed-step fourth-order Runge–Kutta (RK4) solver with a half-step history buffer storing past states at $t - \tau$, $t + \frac{\Delta t}{2} - \tau$, and $t + \Delta t - \tau$, using Hermite midpoint interpolation and zero pre-history for $t < 0$.

* Control Effort ($J_u$): At each step, the solver records the follower control accelerations $u_i(t)$, squares them, and applies trapezoidal integration over $[0, T_{\mathrm{sim}}]$ to obtain each satellite's effort $J_{u,i}$ and the formation-level metric $J_u$.

* String Stability Peak Ratio ($R_{\mathrm{peak}}$): From the simulated tracking-error histories $e_i(t)$, the code extracts each follower's peak error $\max_t \vert{}e_i(t)\vert{}$, finds all active directed follower-to-follower links $(j \to i)$ from the negative off-diagonal entries of $\mathbf{L}_f$, and takes the maximum ratio $\Vert{}e_i\Vert{}_\infty / \Vert{}e_j\Vert{}_\infty$ across all edges.

* Parameter-Plane Heatmaps: A $48 \times 48$ grid of $(K_{\mathrm{p}}, K_{\mathrm{d}})$ points inside $\mathcal{S}_{\mathrm{global}}$ is simulated simultaneously in vectorized dimensionless time ($\tilde{t} = t/\tau$), rescaled back to physical units, and rendered (tripcolor) with a logarithmic scale for $J_\mathrm{u}$ and a diverging red–blue scale centered at $R_{\mathrm{peak}} = 1$.

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
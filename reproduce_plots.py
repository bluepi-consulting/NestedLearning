import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math

def setup_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 300

def plot_cms_schedule():
    print("Generating cms_schedule.png...")
    periods = [1, 16, 128]
    steps = 128
    
    fig, ax = plt.subplots(figsize=(10, 3))
    
    colors = ['#f1c40f', '#e74c3c', '#3498db']
    labels = ['Level 1 (fast)', 'Level 2', 'Level 3 (slow)']
    
    for i, (period, color, label) in enumerate(zip(periods, colors, labels)):
        # Find update steps: (t+1) % period == 0 => t = k*period - 1
        # Range of t is 0 to steps-1
        update_indices = [t for t in range(steps) if (t + 1) % period == 0]
        
        # Plot stems
        # Use a small offset for y to separate lines slightly or just rely on the marker
        y_val = 2 - i # 2, 1, 0 for vertical stacking
        
        # Draw baseline
        # ax.hlines(y_val, 0, steps, color='gray', alpha=0.2, linestyles=':')
        
        # Draw markers
        ax.scatter(update_indices, [y_val] * len(update_indices), 
                   color=color, s=40, label=f'{label} (C={period})', zorder=10)
        
        # Draw vertical lines for visual connection to x-axis (optional, like the original)
        # The original had dense vertical lines for Level 1.
        if period == 1:
            ax.vlines(update_indices, 0, y_val, color=color, alpha=0.5, linewidth=1)
        else:
            ax.vlines(update_indices, 0, y_val, color=color, alpha=0.8, linewidth=1.5)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel('Global step')
    ax.set_title('Multi-time-scale update schedule (periods 1-16-128)', fontsize=14)
    ax.set_xlim(0, steps)
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cms_schedule.png')
    plt.close()

def plot_projection_batched_ellipse():
    print("Generating projection_batched_ellipse.png...")
    # Setup data
    np.random.seed(42)
    d = 2
    B = 128
    alpha = 0.5 # Exaggerated for visualization
    
    # Create correlated data (elliptical distribution)
    # Rotate by 30 degrees and stretch
    theta = np.radians(30)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    scale = np.diag([2.0, 0.5])
    X_base = np.random.randn(B, d)
    X = X_base @ scale @ rot.T
    
    # Compute Gram matrix and Projection
    # P = I - alpha * (1/B) * X^T @ X
    G = (X.T @ X) / B
    P = np.eye(d) - alpha * G
    
    # Create unit circle
    angles = np.linspace(0, 2*np.pi, 200)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    
    # Project circle
    ellipse = circle @ P.T
    
    # Eigenvalues/vectors for annotation
    eigvals, eigvecs = np.linalg.eigh(P)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Plot circle
    ax.plot(circle[:,0], circle[:,1], color='#f1c40f', linewidth=2, label='Unit circle (before)')
    
    # Plot ellipse
    ax.plot(ellipse[:,0], ellipse[:,1], color='#e67e22', linestyle='--', linewidth=2, label='Projected (after)')
    
    # Draw eigenvectors scaled by eigenvalues
    origin = np.zeros(2)
    colors = ['#e91e63', '#9b59b6']
    for i in range(2):
        vec = eigvecs[:, i]
        val = eigvals[i]
        
        # Draw line from origin to edge of ellipse
        end_point = vec * val
        ax.annotate("", xy=end_point, xytext=origin,
                    arrowprops=dict(arrowstyle="-", color=colors[i], lw=2))
        
        # Label
        ax.text(end_point[0], end_point[1]+0.05, f"{val:.2f}", fontsize=10)

    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title('Unit circle (solid) vs after I - α·(XᵀX/B) (dashed)\nNumbers = shrink factors along Gram eigenvectors', fontsize=13)
    ax.set_xlabel('Input dim 1')
    ax.set_ylabel('Input dim 2')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('projection_batched_ellipse.png')
    plt.close()

def plot_projection_delta_vs_angle():
    print("Generating projection_delta_vs_angle.png...")
    # Setup
    x = np.array([1.0, 0.0])
    alpha = 0.8
    
    # Vary angle of u relative to x
    angles_deg = np.linspace(0, 180, 100)
    angles_rad = np.radians(angles_deg)
    
    magnitudes = []
    
    # W is identity for simplicity in this visualization, so we measure ||(P-I)u||
    # change = -alpha * x * (x^T u)
    # norm = alpha * ||x||^2 * |cos(theta)| * ||u||
    # Assuming unit x and u
    
    for theta in angles_rad:
        u = np.array([np.cos(theta), np.sin(theta)])
        # Change vector delta = - alpha * x * (x.T @ u)
        delta = -alpha * x * np.dot(x, u)
        magnitudes.append(np.linalg.norm(delta))
        
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(angles_deg, magnitudes, color='orange', linewidth=3)
    
    ax.set_xlabel('Angle(u, x) in degrees', fontsize=12)
    ax.set_ylabel(r'Change magnitude $|\Delta u\|_2$', fontsize=12)
    ax.set_title('Magnitude of change vs alignment with x', fontsize=16)
    ax.set_xticks(np.arange(0, 181, 25))
    ax.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('projection_delta_vs_angle.png')
    plt.close()

def plot_projection_geometry_outputs():
    print("Generating projection_geometry_outputs.png...")
    # Visualizing output space changes
    np.random.seed(123)
    
    d_in = 2
    d_out = 2
    
    # Random Weight matrix
    W = np.random.randn(d_out, d_in)
    
    # Input vector x (direction to forget)
    x = np.array([0.8, 0.6])
    x = x / np.linalg.norm(x)
    
    alpha = 0.9 # Strong projection
    
    # Projection matrix P = I - alpha * x x^T
    P = np.eye(d_in) - alpha * np.outer(x, x)
    
    # Generate radial lines (u vectors)
    n_lines = 24
    thetas = np.linspace(0, 2*np.pi, n_lines, endpoint=False)
    us = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Colors
    import matplotlib.cm as cm
    colors = cm.rainbow(np.linspace(0, 1, n_lines))
    
    for i in range(n_lines):
        u = us[i]
        
        # Original output y = W u
        y_old = W @ u
        
        # New output y_new = W P u
        y_new = W @ (P @ u)
        
        # Plot solid line for original
        ax.plot([0, y_old[0]], [0, y_old[1]], color=colors[i], linestyle='-', linewidth=1.5)
        
        # Plot dashed line for new
        ax.plot([0, y_new[0]], [0, y_new[1]], color=colors[i], linestyle='--', linewidth=1.5)
        
    ax.set_title(r'Effect of $W \to W(I - \alpha x x^T)$ on outputs (solid: before, dashed: after)', fontsize=14)
    ax.set_xlabel('Output dim 1')
    ax.set_ylabel('Output dim 2')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.axis('equal')
    
    plt.tight_layout()
    plt.savefig('projection_geometry_outputs.png')
    plt.close()

if __name__ == "__main__":
    setup_style()
    plot_cms_schedule()
    plot_projection_batched_ellipse()
    plot_projection_delta_vs_angle()
    plot_projection_geometry_outputs()
    print("All plots generated.")

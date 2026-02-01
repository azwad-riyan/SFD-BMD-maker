import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from beam_engine import calculate_diagrams
import io

# Set page config
st.set_page_config(layout="wide", page_title="Professional SFD & BMD Calculator")

st.title("Professional SFD & BMD Calculator")

# --- Sidebar Inputs ---
st.sidebar.header("Beam Properties")
length = st.sidebar.number_input("Total Beam Length (ft)", min_value=1.0, value=30.0, step=1.0)

st.sidebar.markdown("---")
st.sidebar.header("Loads Manager")

# Helper to manage session state for data editors
if "point_loads_df" not in st.session_state:
    st.session_state.point_loads_df = pd.DataFrame([{"Position (ft)": 0.0, "Magnitude (k)": 0.0}])
if "dist_loads_df" not in st.session_state:
    st.session_state.dist_loads_df = pd.DataFrame([{"Start (ft)": 0.0, "End (ft)": length, "Magnitude (k/ft)": -1.0}])

# CSV Import for Point Loads
with st.sidebar.expander("📂 Import Point Loads (CSV)"):
    st.info("Format: `Position, Magnitude` (one per line)")
    csv_input = st.text_area("Paste CSV Data", height=100, placeholder="Example:\n0, 5.5\n10, -10.0\n20, 5.5")
    if st.button("Import CSV"):
        try:
            from io import StringIO
            data = StringIO(csv_input)
            df_new = pd.read_csv(data, header=None, names=["Position (ft)", "Magnitude (k)"])
            # Validate types
            df_new["Position (ft)"] = pd.to_numeric(df_new["Position (ft)"], errors='coerce')
            df_new["Magnitude (k)"] = pd.to_numeric(df_new["Magnitude (k)"], errors='coerce')
            df_new = df_new.dropna() # Remove invalid rows
            st.session_state.point_loads_df = df_new
            st.success("Imported successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Error parsing CSV: {e}")

st.sidebar.subheader("Point Loads / Reactions")
st.sidebar.info("Pos (+) = Up, Neg (-) = Down")
edited_pl_df = st.sidebar.data_editor(st.session_state.point_loads_df, num_rows="dynamic", key="pl_editor", hide_index=True)

st.sidebar.subheader("Distributed Loads")
st.sidebar.info("Pos (+) = Up, Neg (-) = Down/Gravity")
edited_dl_df = st.sidebar.data_editor(st.session_state.dist_loads_df, num_rows="dynamic", key="dl_editor", hide_index=True)


# --- Graphics Settings ---
st.sidebar.markdown("---")
with st.sidebar.expander("Usage & Style Settings", expanded=True):
    st.subheader("Colors")
    sfd_color = st.color_picker("SFD Line", "#1f77b4")
    sfd_fill = st.color_picker("SFD Fill", "#aec7e8")
    bmd_color = st.color_picker("BMD Line", "#ff7f0e")
    bmd_fill = st.color_picker("BMD Fill", "#ffbb78")
    
    st.subheader("Dimensions & Text")
    fig_width = st.slider("Figure Width", 8, 20, 12, key="fig_w")
    fig_height = st.slider("Figure Height", 8, 20, 14, key="fig_h")
    line_width = st.slider("Line Width", 0.5, 5.0, 2.0, key="lw")
    fill_alpha = st.slider("Fill Opacity", 0.0, 1.0, 0.5, key="fa")
    
    col_t1, col_t2 = st.columns(2)
    font_size = col_t1.number_input("Font Size", 8, 14, 10)
    text_rot = col_t2.radio("Text Orientation", ["Horizontal", "Vertical"])
    is_vertical = (text_rot == "Vertical")
    
    font_weight_opt = st.selectbox("Font Weight", ["Normal", "Bold"])
    fw_val = "bold" if font_weight_opt == "Bold" else "normal"
    
    st.subheader("Load Diagram")
    arrow_density = st.slider("Dist. Load Arrow Density", 1, 10, 5)

# --- Prepare Data for Engine ---
point_loads = []
clean_pl_df = edited_pl_df.dropna()
for index, row in clean_pl_df.iterrows():
    try:
        pos = min(max(0.0, float(row["Position (ft)"])), length)
        mag = float(row["Magnitude (k)"])
        point_loads.append({"position": pos, "magnitude": mag})
    except: continue

dist_loads = []
clean_dl_df = edited_dl_df.dropna()
for index, row in clean_dl_df.iterrows():
    try:
        start = min(max(0.0, float(row["Start (ft)"])), length)
        end = min(max(0.0, float(row["End (ft)"])), length)
        mag = float(row["Magnitude (k/ft)"])
        if start != end:
            dist_loads.append({"start": min(start, end), "end": max(start, end), "magnitude": mag})
    except: continue

# --- Calculate ---
x, shear, moment, key_points = calculate_diagrams(length, point_loads, dist_loads)

# --- Helper: Overlap Filtering ---
def filter_annotations(points_to_annotate, min_dist=1.0):
    """
    Simple 1D filter. 
    points_to_annotate: list of tuples (x_val, y_val, label_text, importance_score)
    importance: Higher keeps it. 10=MaxMoment, 5=LoadPoint, 1=ZeroCross
    """
    sorted_pts = sorted(points_to_annotate, key=lambda i: i[0]) # sort by x
    
    accepted = []
    
    for pt in sorted_pts:
        x_curr = pt[0]
        score_curr = pt[3]
        
        # Check against already accepted
        conflict = False
        remove_indices = []
        
        for i, acc in enumerate(accepted):
            x_acc = acc[0]
            # Simple distance check. If Vertical, x-distance matters most.
            dist_threshold = min_dist
            
            if abs(x_curr - x_acc) < dist_threshold:
                # Conflict! Keep higher score
                if score_curr > acc[3]:
                    remove_indices.append(i) # Mark old one for removal
                    # But we also need to check if we conflict with others? 
                    # Simpler: Just remove the lower score logic locally
                elif score_curr == acc[3]:
                     # If equal, maybe keep both if y-diff is large? 
                     # For now, simplistic: keep first one
                     conflict = True
                else: 
                     conflict = True
        
        # Remove flagged
        for i in sorted(remove_indices, reverse=True):
            accepted.pop(i)
            
        if not conflict:
            accepted.append(pt)
            
    return accepted


# --- Plotting ---
def create_diagrams():
    # Create unified figure with 3 axes sharing X and touching
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = fig.add_gridspec(3, 1, hspace=0, height_ratios=[1, 2, 2])
    
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax2 = fig.add_subplot(gs[2], sharex=ax0)

    # --- 1. Load Diagram ---
    ax0.set_xlim(-0.5, length + 0.5)
    
    # Calculate limits
    max_mag = 1.0
    if dist_loads: max_mag = max(max_mag, max(abs(dl['magnitude']) for dl in dist_loads))
    if point_loads: max_mag = max(max_mag, max(abs(pl['magnitude']) for pl in point_loads))
    ax0.set_ylim(-3.5, 3.5)
    ax0.axis('off')
    
    # Beam
    beam_rect = patches.Rectangle((0, -0.2), length, 0.4, linewidth=2, edgecolor='black', facecolor='white')
    ax0.add_patch(beam_rect)
    
    # Dimensions (Architectural: Segment to Segment)
    # Collect all significant load boundaries specifically for dimensions
    dim_points = set([0.0, length])
    for pl in point_loads: dim_points.add(pl['position'])
    for dl in dist_loads: 
        dim_points.add(dl['start'])
        dim_points.add(dl['end'])
    sorted_dims = sorted(list(dim_points))
    
    dim_y = -1.5
    for i in range(len(sorted_dims)-1):
        x_a = sorted_dims[i]
        x_b = sorted_dims[i+1]
        dist = x_b - x_a
        if dist < 0.1: continue
        
        center = (x_a + x_b)/2
        ax0.annotate("", xy=(x_a, dim_y), xytext=(x_b, dim_y), arrowprops=dict(arrowstyle="<->", color='black', linewidth=0.8))
        ax0.text(center, dim_y + 0.2, f"{dist:.2f}'", ha='center', fontsize=font_size-1)

    # Loads Points
    for pl in point_loads:
        p_x = pl['position']
        mag = pl['magnitude']
        if mag == 0: continue
        is_down = mag < 0
        arrow_tail = 2.0 if is_down else -2.5
        arrow_head = 0.2 if is_down else -0.2
        text_y = arrow_tail + (0.3 if is_down else -0.5)
        
        ax0.annotate("", xy=(p_x, arrow_head), xytext=(p_x, arrow_tail), 
                     arrowprops=dict(arrowstyle="->", linewidth=2, color='red'))
        ax0.text(p_x, text_y, f"{abs(mag):.2f}k", ha='center', fontsize=font_size, color='red', fontweight=fw_val)

    # Loads Distributed
    for dl in dist_loads:
        start, end = dl['start'], dl['end']
        mag = dl['magnitude']
        if mag == 0: continue
        
        # Density controlled arrows
        # Base arrows per foot * density factor
        steps = int((end-start) * arrow_density)
        steps = max(2, steps) # at least 2 arrows
        x_arrows = np.linspace(start, end, steps)
        
        is_down = mag < 0
        base_y = 0.2 if is_down else -0.2
        top_y = 1.0 if is_down else -1.0
        col = 'blue'
        
        for xa in x_arrows:
            ax0.annotate("", xy=(xa, base_y), xytext=(xa, top_y), arrowprops=dict(arrowstyle="->", color=col))
        ax0.plot([start, end], [top_y, top_y], color=col, linewidth=1)
        ax0.text((start+end)/2, top_y + (0.3 if is_down else -0.4), f"{abs(mag):.2f} k/ft", ha='center', color=col, fontsize=font_size, fontweight=fw_val)

    # --- Common Dotted Lines ---
    # Draw continuous lines by plotting on same X on all axes, but simpler to just draw vertical line on the whole figure?
    # Actually, drawing on each axes with clip_on=False might work to bridge gap, but easiest is just separate axvlines.
    # Since HSPACE=0, they will touch visually.
    for kp in key_points:
        for ax in [ax0, ax1, ax2]:
            ax.axvline(kp, color='gray', linestyle=':', alpha=0.5, linewidth=1)

    # --- 2. SFD ---
    ax1.plot(x, shear, color=sfd_color, linewidth=line_width)
    ax1.fill_between(x, shear, 0, color=sfd_fill, alpha=fill_alpha)
    ax1.axhline(0, color='black', linewidth=1)
    ax1.set_ylabel("SFD (k)", fontsize=font_size, fontweight='bold')
    ax1.margins(y=0.15)
    
    # Smart Annotation SFD
    # Candidates
    cands_sfd = []
    
    # Prioritize Key Points
    # 1. Start/End/Loads (Score 5)
    imp_points = set(sorted_dims)
    
    # 2. Add zero shear (Score 1) - included in key_points
    for kp in key_points:
        idx = (np.abs(x - kp)).argmin()
        val = shear[idx]
        score = 5 if kp in imp_points else 1
        cands_sfd.append( (kp, val, f"{val:.2f}k", score) )
        
    filtered_sfd = filter_annotations(cands_sfd, min_dist = length*0.04) # 4% of length threshold
    
    for (kp, val, txt, score) in filtered_sfd:
        va = 'bottom' if val >= 0 else 'top'
        rot = 90 if is_vertical else 0
        y_off = (max(shear)-min(shear))*0.05 * (1 if val>=0 else -1)
        ax1.text(kp, val, txt, ha='center', va=va, rotation=rot,
                 fontsize=font_size, fontweight=fw_val,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=0.5))

    # --- 3. BMD ---
    ax2.plot(x, moment, color=bmd_color, linewidth=line_width)
    ax2.fill_between(x, moment, 0, color=bmd_fill, alpha=fill_alpha)
    ax2.axhline(0, color='black', linewidth=1)
    ax2.set_ylabel("BMD (k-ft)", fontsize=font_size, fontweight='bold')
    ax2.set_xlabel("Distance (ft)", fontsize=font_size)
    ax2.margins(y=0.15)
    
    # Smart Annotation BMD
    cands_bmd = []
    # Peaks are critical (Score 10)
    idx_max = np.argmax(moment)
    idx_min = np.argmin(moment)
    
    for kp in key_points:
        idx = (np.abs(x - kp)).argmin()
        val = moment[idx]
        score = 3
        # Bonus score if it's GLobal Max/Min
        if idx == idx_max or idx == idx_min: score = 10
        
        cands_bmd.append( (kp, val, f"{val:.2f} k-ft", score) )
        
    filtered_bmd = filter_annotations(cands_bmd, min_dist = length*0.04)
    
    for (kp, val, txt, score) in filtered_bmd:
        va = 'bottom' if val >= 0 else 'top'
        rot = 90 if is_vertical else 0
        # For vertical text, handle alignment differently to avoid running into line
        if is_vertical:    
             va = 'center'
             ha = 'right' if val >=0 else 'left'
             # slightly shift x?
        
        ax2.text(kp, val, txt, ha='center', va=va, rotation=rot,
                 fontsize=font_size, fontweight=fw_val,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=0.5))

    return fig

fig = create_diagrams()
st.pyplot(fig)

# --- Export Options ---
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=300, bbox_inches='tight')
st.download_button("Download Professional Diagram (PNG)", data=buf, file_name="sfd_bmd_diagram.png", mime="image/png")

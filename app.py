"""
Linear Algebra Final Project
Interactive web app: Vector Operations & Visualization + Geometric Transformations
Built with Python, NumPy, Plotly, Pillow and Streamlit.
"""

import heapq
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(
    page_title="Linear Algebra Lab",
    page_icon="📐",
    layout="wide",
)

C_A = "#1F6F8B"       # vector a
C_B = "#D1495B"       # vector b
C_RES = "#2E8B57"     # result
C_AUX = "#7A7F87"     # helper lines
C_PROJ = "#E0A100"    # projection


def fmt(x, d=3):
    """Format a number without trailing zeros or '-0'."""
    x = float(x)
    if abs(x) < 10 ** (-d):
        return "0"
    return f"{x:.{d}f}".rstrip("0").rstrip(".")


def vec_latex(v, d=3):
    return r"\begin{bmatrix}" + r" \\ ".join(fmt(c, d) for c in v) + r"\end{bmatrix}"


def mat_latex(M, d=3):
    rows = [" & ".join(fmt(x, d) for x in row) for row in M]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def vector_input(label, defaults, dim, key):
    """Row of number inputs for one vector; returns a NumPy array of length dim."""
    st.markdown(f"**{label}**")
    cols = st.columns(dim)
    names = ["x", "y", "z"]
    vals = []
    for i in range(dim):
        vals.append(
            cols[i].number_input(
                names[i], value=float(defaults[i]), step=0.5, key=f"{key}_{names[i]}"
            )
        )
    return np.array(vals, dtype=float)


def pad3(v, dim):
    """Return vector as length-3 array (z = 0 for 2D)."""
    v = np.asarray(v, dtype=float)
    return np.concatenate([v, np.zeros(3 - len(v))]) if len(v) < 3 else v


def build_figure(dim, arrows, m, extras=None, arc=None, title=None):
    """
    arrows: list of dicts {origin, vec, name, color, dash}
    m: half-width of the (square / cubic) plotting window
    extras: list of ready-made Plotly traces to add
    arc: optional (centre, radius, angle_start, angle_end) for the 2D angle arc
    """
    fig = go.Figure()

    for a in arrows:
        o = np.asarray(a["origin"], dtype=float)
        v = np.asarray(a["vec"], dtype=float)
        tip = o + v
        dash = "dash" if a.get("dash") else "solid"
        if dim == 2:
            fig.add_trace(
                go.Scatter(
                    x=[o[0], tip[0]],
                    y=[o[1], tip[1]],
                    mode="lines",
                    line=dict(color=a["color"], width=4, dash=dash),
                    name=a["name"],
                    hovertemplate=a["name"] + "<br>(%{x:.3f}, %{y:.3f})<extra></extra>",
                )
            )
            if np.linalg.norm(v) > 1e-12:
                fig.add_annotation(
                    x=tip[0], y=tip[1], ax=o[0], ay=o[1],
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=3,
                    arrowcolor=a["color"], text="",
                )
        else:
            fig.add_trace(
                go.Scatter3d(
                    x=[o[0], tip[0]], y=[o[1], tip[1]], z=[o[2], tip[2]],
                    mode="lines",
                    line=dict(color=a["color"], width=7, dash=dash),
                    name=a["name"],
                )
            )
            if np.linalg.norm(v) > 1e-12:
                fig.add_trace(
                    go.Cone(
                        x=[tip[0]], y=[tip[1]], z=[tip[2]],
                        u=[v[0]], v=[v[1]], w=[v[2]],
                        anchor="tip", sizemode="absolute", sizeref=m * 0.18,
                        showscale=False,
                        colorscale=[[0, a["color"]], [1, a["color"]]],
                        hoverinfo="skip", showlegend=False,
                    )
                )

    for t in extras or []:
        fig.add_trace(t)

    if dim == 2 and arc is not None:
        centre, r, t0, t1 = arc
        th = np.linspace(t0, t1, 40)
        fig.add_trace(
            go.Scatter(
                x=centre[0] + r * np.cos(th), y=centre[1] + r * np.sin(th),
                mode="lines", line=dict(color=C_AUX, width=2),
                name="angle θ", hoverinfo="skip",
            )
        )

    if dim == 2:
        fig.update_xaxes(range=[-m, m], zeroline=True, zerolinewidth=2,
                         zerolinecolor="#444", gridcolor="#E3E7EB", title="x")
        fig.update_yaxes(range=[-m, m], zeroline=True, zerolinewidth=2,
                         zerolinecolor="#444", gridcolor="#E3E7EB",
                         scaleanchor="x", scaleratio=1, title="y")
        fig.update_layout(plot_bgcolor="white", height=520)
    else:
        axis = dict(range=[-m, m], backgroundcolor="white", gridcolor="#D5DADF",
                    zerolinecolor="#444", zerolinewidth=3)
        fig.update_layout(
            scene=dict(
                xaxis=dict(title="x", **axis),
                yaxis=dict(title="y", **axis),
                zaxis=dict(title="z", **axis),
                aspectmode="cube",
            ),
            height=600,
        )
    fig.update_layout(
        title=title,
        margin=dict(l=10, r=10, t=50 if title else 10, b=10),
        legend=dict(orientation="h", y=-0.08),
    )
    return fig


def window_size(*vectors):
    """Half-width of the plotting window so every point is visible."""
    big = max(float(np.max(np.abs(v))) if len(v) else 0.0 for v in vectors)
    return max(big * 1.25, 1.0)

def vector_menu():
    st.header("Vector operations and visualization")
    st.write(
        "Enter vector components, choose an operation, and see the calculation "
        "and the geometry side by side."
    )

    ops = [
        "Vector addition",
        "Vector subtraction",
        "Scalar multiplication",
        "Dot product",
        "Cross product",
        "Vector magnitude",
        "Angle between two vectors",
        "Vector projection",
    ]

    left, right = st.columns([1, 2], gap="large")

    with left:
        op = st.selectbox("Operation", ops)

        if op == "Cross product":
            dim = 3
            st.info("The cross product is defined for 3D vectors, so this operation always uses 3D.")
        else:
            dim = 3 if st.radio("Dimension", ["2D", "3D"], horizontal=True) == "3D" else 2

        defaults_a = [3, 2, 1] if dim == 3 else [3, 2]
        defaults_b = [1, 3, 2] if dim == 3 else [1, 3]
        a = vector_input("Vector a", defaults_a, dim, f"a{dim}")
        needs_b = op not in ("Scalar multiplication", "Vector magnitude")
        b = vector_input("Vector b", defaults_b, dim, f"b{dim}") if needs_b else None
        k = None
        if op == "Scalar multiplication":
            k = st.slider("Scalar k", -4.0, 4.0, 2.0, 0.1)

    O = np.zeros(dim)
    arrows, extras, arc, title = [], [], None, None

    def arrow(origin, vec, name, color, dash=False):
        return dict(origin=origin, vec=vec, name=name, color=color, dash=dash)

    steps = []   # list of LaTeX strings shown under the title
    notes = []   # plain-text results

    # ---------------- operations ----------------
    if op == "Vector addition":
        r = a + b
        arrows = [
            arrow(O, a, "a", C_A),
            arrow(a, b, "b (placed at tip of a)", C_B, True),
            arrow(O, r, "a + b", C_RES),
        ]
        m = window_size(a, b, r)
        steps = [
            r"\mathbf{a}+\mathbf{b}=" + vec_latex(a) + "+" + vec_latex(b) + "=" + vec_latex(r)
        ]
        notes = ["Tip-to-tail rule: the sum goes from the start of a to the end of b."]

    elif op == "Vector subtraction":
        r = a - b
        arrows = [
            arrow(O, a, "a", C_A),
            arrow(O, b, "b", C_B),
            arrow(b, r, "a − b (from tip of b to tip of a)", C_AUX, True),
            arrow(O, r, "a − b (from origin)", C_RES),
        ]
        m = window_size(a, b, r)
        steps = [
            r"\mathbf{a}-\mathbf{b}=" + vec_latex(a) + "-" + vec_latex(b) + "=" + vec_latex(r)
        ]
        notes = ["The dashed arrow shows a − b as the vector that points from b to a."]

    elif op == "Scalar multiplication":
        r = k * a
        arrows = [arrow(O, a, "a", C_A), arrow(O, r, f"{fmt(k, 2)}·a", C_RES)]
        m = window_size(a, r)
        steps = [
            rf"{fmt(k, 2)}\,\mathbf{{a}}=" + fmt(k, 2) + vec_latex(a) + "=" + vec_latex(r)
        ]
        notes = [
            "The result is stretched when |k| > 1, shrunk when |k| < 1, "
            "and points the opposite way when k < 0."
        ]

    elif op == "Dot product":
        d = float(np.dot(a, b))
        nb2 = float(np.dot(b, b))
        proj = (d / nb2) * b if nb2 > 0 else np.zeros(dim)
        arrows = [
            arrow(O, a, "a", C_A),
            arrow(O, b, "b", C_B),
            arrow(O, proj, "projection of a on b", C_PROJ),
        ]
        m = window_size(a, b)
        terms = " + ".join(f"({fmt(x)})({fmt(y)})" for x, y in zip(a, b))
        steps = [r"\mathbf{a}\cdot\mathbf{b}=" + terms + "=" + fmt(d)]
        if abs(d) < 1e-9:
            notes.append("The dot product is 0, so the vectors are orthogonal (perpendicular).")
        else:
            notes.append(
                "Positive dot product: the vectors point in broadly the same direction."
                if d > 0
                else "Negative dot product: the vectors point in broadly opposite directions."
            )

    elif op == "Cross product":
        c = np.cross(a, b)
        corners = np.array([O, a, a + b, b])
        extras = [
            go.Mesh3d(
                x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
                i=[0, 0], j=[1, 2], k=[2, 3],
                color=C_AUX, opacity=0.25, name="parallelogram of a and b",
                showlegend=True, hoverinfo="skip",
            )
        ]
        arrows = [
            arrow(O, a, "a", C_A),
            arrow(O, b, "b", C_B),
            arrow(O, c, "a × b", C_RES),
        ]
        m = window_size(a, b, c, a + b)
        steps = [
            r"\mathbf{a}\times\mathbf{b}="
            + r"\begin{bmatrix}"
            + rf"({fmt(a[1])})({fmt(b[2])})-({fmt(a[2])})({fmt(b[1])}) \\ "
            + rf"({fmt(a[2])})({fmt(b[0])})-({fmt(a[0])})({fmt(b[2])}) \\ "
            + rf"({fmt(a[0])})({fmt(b[1])})-({fmt(a[1])})({fmt(b[0])})"
            + r"\end{bmatrix}="
            + vec_latex(c)
        ]
        area = float(np.linalg.norm(c))
        notes = [
            f"|a × b| = {fmt(area)} is the area of the shaded parallelogram.",
            f"a·(a×b) = {fmt(np.dot(a, c))} and b·(a×b) = {fmt(np.dot(b, c))} "
            "— both are 0, so the result is perpendicular to a and b.",
        ]
        if area < 1e-9:
            notes.append("a and b are parallel (or one is zero), so a × b = 0.")

    elif op == "Vector magnitude":
        mag = float(np.linalg.norm(a))
        arrows = [arrow(O, a, f"a  (|a| = {fmt(mag)})", C_A)]
        m = window_size(a)
        squares = " + ".join(f"({fmt(x)})^2" for x in a)
        steps = [r"\|\mathbf{a}\|=\sqrt{" + squares + "}=" + fmt(mag)]
        if mag > 0:
            unit = a / mag
            steps.append(r"\hat{\mathbf{a}}=\frac{\mathbf{a}}{\|\mathbf{a}\|}=" + vec_latex(unit))

    elif op == "Angle between two vectors":
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        arrows = [arrow(O, a, "a", C_A), arrow(O, b, "b", C_B)]
        m = window_size(a, b)
        if na == 0 or nb == 0:
            st.error("The angle is undefined when one of the vectors is the zero vector.")
            return
        cos_t = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
        theta = float(np.arccos(cos_t))
        steps = [
            r"\cos\theta=\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}="
            + rf"\frac{{{fmt(np.dot(a, b))}}}{{({fmt(na)})({fmt(nb)})}}={fmt(cos_t, 4)}",
            rf"\theta=\arccos({fmt(cos_t, 4)})={fmt(np.degrees(theta), 2)}^\circ"
            rf"={fmt(theta, 4)}\ \text{{rad}}",
        ]
        if dim == 2:
            t0, t1 = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
            # draw the short arc between the two directions
            diff = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi
            arc = (O, 0.3 * min(na, nb), t0, t0 + diff)
        notes = [f"θ = {fmt(np.degrees(theta), 2)}°"]

    else:  # Vector projection
        nb2 = float(np.dot(b, b))
        if nb2 == 0:
            st.error("You cannot project onto the zero vector. Change vector b.")
            return
        coef = float(np.dot(a, b)) / nb2
        proj = coef * b
        perp = a - proj
        arrows = [
            arrow(O, a, "a", C_A),
            arrow(O, b, "b", C_B),
            arrow(O, proj, "proj_b(a)", C_PROJ),
            arrow(proj, perp, "a − proj_b(a)  (⟂ b)", C_AUX, True),
        ]
        m = window_size(a, b, proj)
        steps = [
            r"\operatorname{proj}_{\mathbf{b}}\mathbf{a}="
            r"\frac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{b}\cdot\mathbf{b}}\,\mathbf{b}="
            + rf"\frac{{{fmt(np.dot(a, b))}}}{{{fmt(nb2)}}}"
            + vec_latex(b)
            + "="
            + vec_latex(proj)
        ]
        notes = [
            f"Scalar projection (length along b) = {fmt(np.dot(a, b) / np.sqrt(nb2))}",
            "The dashed segment is perpendicular to b.",
        ]

    with right:
        fig = build_figure(dim, arrows, m, extras=extras, arc=arc)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Calculation")
    for s in steps:
        st.latex(s)
    for n in notes:
        st.write(n)


# ---------------------------------------------------------------------------
# MENU 2 – Geometric transformations
# ---------------------------------------------------------------------------
def sample_image():
    """A small asymmetric picture so rotations / reflections are easy to see."""
    w, h = 400, 300
    img = Image.new("RGBA", (w, h), (232, 240, 246, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=(31, 111, 139, 255), width=6)
    # letter "F"
    d.polygon(
        [(110, 60), (260, 60), (260, 95), (150, 95), (150, 135), (230, 135),
         (230, 168), (150, 168), (150, 245), (110, 245)],
        fill=(31, 111, 139, 255),
    )
    d.ellipse([300, 40, 360, 100], fill=(209, 73, 91, 255))      # red dot: top-right
    d.polygon([(40, 250), (80, 250), (60, 215)], fill=(224, 161, 0, 255))  # triangle: bottom-left
    return img


def transformation_matrix(kind, p):
    """3×3 homogeneous matrix in the usual math orientation (x right, y up)."""
    if kind == "Rotation":
        t = np.radians(p["angle"])
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if kind == "Scaling":
        return np.array([[p["sx"], 0, 0], [0, p["sy"], 0], [0, 0, 1]])
    if kind == "Reflection":
        table = {
            "Across the x-axis": [[1, 0], [0, -1]],
            "Across the y-axis": [[-1, 0], [0, 1]],
            "Across the line y = x": [[0, 1], [1, 0]],
            "Across the line y = −x": [[0, -1], [-1, 0]],
            "Through the origin": [[-1, 0], [0, -1]],
        }
        R = np.array(table[p["axis"]], dtype=float)
        M = np.eye(3)
        M[:2, :2] = R
        return M
    if kind == "Shearing":
        return np.array([[1, p["kx"], 0], [p["ky"], 1, 0], [0, 0, 1]])
    # Translation
    return np.array([[1, 0, p["tx"]], [0, 1, p["ty"]], [0, 0, 1]])


def apply_matrix_to_image(img, M):
    """
    Apply the 3×3 matrix M (math orientation, origin at the image centre) to the image.
    Returns the transformed RGBA image on a canvas large enough to hold both the
    original frame and the result.
    """
    W, H = img.size
    F = np.diag([1.0, -1.0, 1.0])       # flip y: pixel coords (y down) <-> math coords (y up)
    P = F @ M @ F                       # same transformation in pixel orientation

    corners = np.array(
        [[-W / 2, -H / 2, 1], [W / 2, -H / 2, 1], [W / 2, H / 2, 1], [-W / 2, H / 2, 1]]
    ).T
    moved = P @ corners
    allx = np.concatenate([moved[0], corners[0]])
    ally = np.concatenate([moved[1], corners[1]])
    minx, maxx = np.floor(allx.min()), np.ceil(allx.max())
    miny, maxy = np.floor(ally.min()), np.ceil(ally.max())
    out_w, out_h = int(maxx - minx), int(maxy - miny)
    if out_w > 4000 or out_h > 4000:
        raise ValueError("The result is too large to display. Reduce the scale, shear or translation.")

    # PIL needs the inverse map: output pixel (u, v) -> source pixel
    Ainv = np.linalg.inv(P)
    a, b = Ainv[0, 0], Ainv[0, 1]
    d, e = Ainv[1, 0], Ainv[1, 1]
    c = a * minx + b * miny + Ainv[0, 2] + W / 2
    f = d * minx + e * miny + Ainv[1, 2] + H / 2
    out = img.transform(
        (out_w, out_h), Image.AFFINE, (a, b, c, d, e, f),
        resample=Image.BICUBIC, fillcolor=(0, 0, 0, 0),
    )
    return out


def transform_menu():
    st.header("Geometric transformations")
    st.write(
        "Upload an image, pick a transformation, and adjust its parameters. "
        "All transformations are applied about the centre of the image using "
        "3×3 homogeneous matrices."
    )

    up = st.file_uploader("Upload an image (PNG or JPG)", type=["png", "jpg", "jpeg"])
    if up is not None:
        img = Image.open(up).convert("RGBA")
        img.thumbnail((500, 500))
    else:
        img = sample_image()
        st.caption("No image uploaded yet, so a sample image is shown.")

    kind = st.selectbox(
        "Transformation", ["Rotation", "Scaling", "Reflection", "Shearing", "Translation"]
    )

    params, desc = {}, ""
    pcol, _ = st.columns([1, 1])
    with pcol:
        if kind == "Rotation":
            params["angle"] = st.slider("Angle θ (degrees, counter-clockwise)", -360, 360, 45)
            desc = f"θ = {params['angle']}°"
        elif kind == "Scaling":
            params["sx"] = st.slider("Scale factor in x (sₓ)", -3.0, 3.0, 1.5, 0.1)
            params["sy"] = st.slider("Scale factor in y (s_y)", -3.0, 3.0, 0.8, 0.1)
            if abs(params["sx"]) < 0.05 or abs(params["sy"]) < 0.05:
                st.warning("A scale factor near 0 collapses the image onto a line. Use |s| ≥ 0.1.")
                return
            desc = f"sₓ = {params['sx']}, s_y = {params['sy']}"
        elif kind == "Reflection":
            params["axis"] = st.selectbox(
                "Reflect",
                ["Across the x-axis", "Across the y-axis", "Across the line y = x",
                 "Across the line y = −x", "Through the origin"],
            )
            desc = params["axis"]
        elif kind == "Shearing":
            params["kx"] = st.slider("Horizontal shear (kₓ): x′ = x + kₓ·y", -1.5, 1.5, 0.5, 0.1)
            params["ky"] = st.slider("Vertical shear (k_y): y′ = y + k_y·x", -1.5, 1.5, 0.0, 0.1)
            desc = f"kₓ = {params['kx']}, k_y = {params['ky']}"
        else:
            params["tx"] = st.slider("Shift right (tₓ, pixels)", -300, 300, 80, 5)
            params["ty"] = st.slider("Shift up (t_y, pixels)", -300, 300, 40, 5)
            desc = f"tₓ = {params['tx']} px, t_y = {params['ty']} px"

    M = transformation_matrix(kind, params)

    try:
        result = apply_matrix_to_image(img, M)
    except ValueError as err:
        st.error(str(err))
        return

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Original image")
        st.image(img, width="stretch")
        st.caption(f"{img.size[0]} × {img.size[1]} px")
    with c2:
        st.subheader("Transformed image")
        st.image(result, width="stretch")
        st.caption(f"{kind}: {desc}")
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        st.download_button("Download result (PNG)", buf.getvalue(), "transformed.png", "image/png")

    st.subheader("Parameters and transformation matrix")
    st.write(f"**{kind}** — {desc}")
    st.latex(
        r"\begin{bmatrix}x'\\y'\\1\end{bmatrix}="
        + mat_latex(M)
        + r"\begin{bmatrix}x\\y\\1\end{bmatrix}"
    )
    det = np.linalg.det(M[:2, :2])
    msg = f"Determinant of the 2×2 linear part = {fmt(det, 3)}. "
    if kind == "Translation":
        msg += "Translation is not a linear map in 2D, which is why we use the 3×3 homogeneous form."
    elif det < 0:
        msg += "A negative determinant means orientation is flipped (a mirror image)."
    else:
        msg += f"Areas are multiplied by {fmt(abs(det), 3)}."
    st.caption(msg)


# ---------------------------------------------------------------------------
# MENU 3 – Shortest path between two cities on Java Island (Dijkstra)
# ---------------------------------------------------------------------------
# Approximate coordinates (lat, lon) of the cities (nodes of the graph)
JAVA_CITIES = {
    "Serang": (-6.12, 106.15),
    "Jakarta": (-6.21, 106.85),
    "Bogor": (-6.60, 106.80),
    "Bandung": (-6.92, 107.61),
    "Cirebon": (-6.71, 108.56),
    "Tasikmalaya": (-7.33, 108.22),
    "Tegal": (-6.87, 109.14),
    "Purwokerto": (-7.43, 109.25),
    "Pekalongan": (-6.89, 109.68),
    "Semarang": (-6.97, 110.42),
    "Yogyakarta": (-7.80, 110.36),
    "Surakarta": (-7.57, 110.82),
    "Madiun": (-7.63, 111.52),
    "Kediri": (-7.82, 112.01),
    "Surabaya": (-7.25, 112.75),
    "Malang": (-7.98, 112.63),
    "Probolinggo": (-7.75, 113.22),
    "Jember": (-8.17, 113.70),
    "Banyuwangi": (-8.22, 114.37),
}

# Approximate road distances in km (edges of the graph). Check them against a
# map service and edit this list if your lecturer gives a specific data set.
JAVA_ROADS = [
    ("Serang", "Jakarta", 85), ("Jakarta", "Bogor", 60), ("Jakarta", "Bandung", 150),
    ("Bogor", "Bandung", 120), ("Jakarta", "Cirebon", 250), ("Bandung", "Cirebon", 130),
    ("Bandung", "Tasikmalaya", 110), ("Cirebon", "Tegal", 60), ("Tegal", "Pekalongan", 70),
    ("Pekalongan", "Semarang", 95), ("Tegal", "Purwokerto", 85), ("Cirebon", "Purwokerto", 150),
    ("Tasikmalaya", "Purwokerto", 130), ("Purwokerto", "Yogyakarta", 190),
    ("Semarang", "Yogyakarta", 115), ("Semarang", "Surakarta", 100),
    ("Surakarta", "Yogyakarta", 65), ("Surakarta", "Madiun", 100), ("Madiun", "Kediri", 80),
    ("Madiun", "Surabaya", 170), ("Kediri", "Surabaya", 120), ("Kediri", "Malang", 105),
    ("Malang", "Surabaya", 95), ("Surabaya", "Probolinggo", 100), ("Malang", "Probolinggo", 90),
    ("Probolinggo", "Jember", 100), ("Jember", "Banyuwangi", 100),
]


def build_graph(roads):
    """Undirected weighted graph as an adjacency list: {city: [(neighbour, km), ...]}."""
    graph = {c: [] for c in JAVA_CITIES}
    for u, v, w in roads:
        graph[u].append((v, w))
        graph[v].append((u, w))
    return graph


def dijkstra(graph, source, target):
    """
    Dijkstra's algorithm with a priority queue.
    Returns (distance, path, log) where log records every step for display.
    """
    dist = {c: float("inf") for c in graph}
    prev = {}
    dist[source] = 0
    heap = [(0, source)]
    visited = set()
    log = []
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        updated = []
        if u != target:
            for v, w in graph[u]:
                if v not in visited and d + w < dist[v]:
                    dist[v] = d + w
                    prev[v] = u
                    heapq.heappush(heap, (dist[v], v))
                    updated.append(f"{v} → {dist[v]}")
        log.append({
            "Step": len(log) + 1,
            "City visited": u,
            "Shortest distance from start (km)": d,
            "Distances updated": ", ".join(updated) if updated else "–",
        })
        if u == target:
            break
    if dist[target] == float("inf"):
        return None, [], log
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return dist[target], path[::-1], log


def adjacency_matrix(graph):
    names = list(graph)
    idx = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)))
    for u, nbrs in graph.items():
        for v, w in nbrs:
            A[idx[u], idx[v]] = w
    return pd.DataFrame(A, index=names, columns=names)


def shortest_path_menu():
    st.header("Shortest path between two cities on Java Island")
    st.write(
        "Cities are the nodes of a weighted graph and roads are the edges, with road "
        "distance in kilometres as the weight. The route is found with Dijkstra's algorithm."
    )
    graph = build_graph(JAVA_ROADS)
    cities = sorted(JAVA_CITIES)

    c1, c2 = st.columns(2)
    start = c1.selectbox("Start city", cities, index=cities.index("Jakarta"))
    goal = c2.selectbox("Destination city", cities, index=cities.index("Surabaya"))

    if start == goal:
        st.info("Choose two different cities.")
        return

    dist, path, log = dijkstra(graph, start, goal)
    if dist is None:
        st.error("No route exists between these cities in the current graph.")
        return

    st.success(f"Shortest distance: **{dist} km**")
    st.write("**Route:** " + " → ".join(path))

    # Map: all roads in grey, the shortest route in red
    fig = go.Figure()
    for u, v, w in JAVA_ROADS:
        fig.add_trace(go.Scattermap(
            lat=[JAVA_CITIES[u][0], JAVA_CITIES[v][0]],
            lon=[JAVA_CITIES[u][1], JAVA_CITIES[v][1]],
            mode="lines", line=dict(width=2, color="#9AA3AB"),
            hoverinfo="skip", showlegend=False,
        ))
    fig.add_trace(go.Scattermap(
        lat=[JAVA_CITIES[c][0] for c in path],
        lon=[JAVA_CITIES[c][1] for c in path],
        mode="lines", line=dict(width=6, color=C_B), name="Shortest route",
    ))
    fig.add_trace(go.Scattermap(
        lat=[v[0] for v in JAVA_CITIES.values()],
        lon=[v[1] for v in JAVA_CITIES.values()],
        mode="markers+text", text=list(JAVA_CITIES), textposition="top right",
        marker=dict(size=9, color=C_A), name="Cities", hoverinfo="text",
    ))
    fig.update_layout(
        map=dict(style="open-street-map", center=dict(lat=-7.4, lon=110.2), zoom=5.6),
        height=560, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", y=1.02),
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Distance of each leg")
    legs = []
    for u, v in zip(path[:-1], path[1:]):
        w = next(w for n, w in graph[u] if n == v)
        legs.append({"From": u, "To": v, "Distance (km)": w})
    st.dataframe(pd.DataFrame(legs), hide_index=True, width="stretch")

    with st.expander("Dijkstra step by step"):
        st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch")

    with st.expander("Graph as an adjacency matrix (linear algebra view)"):
        st.write("Entry (i, j) is the road distance between city i and city j; 0 means no direct road.")
        st.dataframe(adjacency_matrix(graph), width="stretch")


# ---------------------------------------------------------------------------
# MENU – Team profile  (EDIT THE VALUES BELOW WITH YOUR GROUP'S DATA)
# ---------------------------------------------------------------------------
PROJECT_TITLE = "Linear Algebra Lab: Vectors, Geometric Transformations and Java Route Finder"
GROUP_NUMBER = "1"
TEAM_MEMBERS = [
    {"No.": 1, "Student ID": "00000001", "Full Name": "Member Name 1", "Role": "Vector menu"},
    {"No.": 2, "Student ID": "00000002", "Full Name": "Member Name 2", "Role": "Transformation menu"},
    {"No.": 3, "Student ID": "00000003", "Full Name": "Member Name 3", "Role": "Java Route Finder"},
]
GITHUB_URL = "https://github.com/USERNAME/REPOSITORY"
VIDEO_URL = "https://youtube.com/your-video-link"


def team_profile_menu():
    st.header("Team profile")
    st.subheader(PROJECT_TITLE)
    st.write(f"**Group number:** {GROUP_NUMBER}")

    st.markdown("#### Group members")
    st.dataframe(pd.DataFrame(TEAM_MEMBERS), hide_index=True, width="stretch")

    st.markdown("#### About this project")
    st.write(
        "This web application connects Linear Algebra with computation and visualization. "
        "It lets users explore vector operations in 2D and 3D, see how matrices transform "
        "images, and find the shortest route between cities on Java Island."
    )

    st.markdown("#### Tools used")
    st.write("Python, Visual Studio Code, Streamlit, GitHub, Streamlit Community Cloud")

    st.markdown("#### Links")
    c1, c2 = st.columns(2)
    c1.link_button("GitHub repository", GITHUB_URL, width="stretch")
    c2.link_button("Video presentation", VIDEO_URL, width="stretch")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("Linear Algebra Lab")
menu = st.sidebar.radio(
    "Menu",
    [
        "Team Profile",
        "Vector Operations and Visualization",
        "Geometric Transformations",
        "Java Route Finder",
    ],
)
st.sidebar.caption("Linear Algebra Final Project")

if menu == "Team Profile":
    team_profile_menu()
elif menu == "Vector Operations and Visualization":
    vector_menu()
elif menu == "Geometric Transformations":
    transform_menu()
else:
    shortest_path_menu()
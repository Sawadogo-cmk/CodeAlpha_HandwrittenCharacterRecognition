"""
Streamlit app for Handwritten Digit Recognition.
Run from project root: streamlit run app/streamlit_app.py
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except ImportError:
    CANVAS_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_mnist.h5")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

VIOLET = "#A78BFA"
CYAN = "#67E8F9"
PINK = "#F472B6"
MUTED = "#2A2A55"

st.set_page_config(
    page_title="Digit recognition",
    page_icon=":material/draw:",
    layout="wide",
)

# ---------------------------------------------------------------- styles --
STYLES = f"""
<style>
.stApp {{
  background:
    radial-gradient(900px 500px at 10% -10%, rgba(167,139,250,.18), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(103,232,249,.12), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(244,114,182,.10), transparent 60%),
    #07071A;
}}
.hero {{ text-align:center; padding: 1.2rem 0 1.6rem; }}
.hero .eyebrow {{
  display:inline-block; font-size:.78rem; letter-spacing:.18em; text-transform:uppercase;
  color:{CYAN}; border:1px solid rgba(103,232,249,.35); border-radius:999px;
  padding:.35rem .9rem; background:rgba(103,232,249,.06);
}}
.hero h1 {{
  font-family:'Sora',sans-serif; font-weight:800; font-size:clamp(2rem,5vw,3.4rem);
  line-height:1.1; margin:.9rem 0 .6rem;
  background:linear-gradient(90deg,{VIOLET} 0%,{CYAN} 50%,{PINK} 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}}
.hero p {{ color:#A9A6D6; font-size:1.05rem; margin:0 auto; max-width:620px; }}
.chips {{ display:flex; gap:.6rem; justify-content:center; flex-wrap:wrap; margin-top:1.2rem; }}
.chip {{
  background:rgba(255,255,255,.04); border:1px solid #24244A; border-radius:999px;
  padding:.4rem .9rem; font-size:.88rem; color:#D9D6FF;
}}
.chip b {{ color:{VIOLET}; }}

.st-key-card_input, .st-key-card_result {{
  background:linear-gradient(180deg,rgba(25,25,60,.75),rgba(14,14,38,.75));
  border:1px solid #24244A; border-radius:22px; padding:1.5rem 1.6rem;
  box-shadow:0 20px 60px -20px rgba(167,139,250,.35), inset 0 1px 0 rgba(255,255,255,.05);
  backdrop-filter:blur(10px);
}}
.st-key-canvas_wrap iframe {{
  border-radius:18px; box-shadow:0 0 0 1px #2E2E60, 0 0 40px -6px rgba(103,232,249,.35);
}}

.result {{ display:flex; align-items:center; gap:2rem; flex-wrap:wrap; }}
.ring {{
  --p:0; width:170px; height:170px; border-radius:50%; flex:none;
  background:conic-gradient({VIOLET} 0%, {CYAN} calc(var(--p)*1%), #1C1C42 calc(var(--p)*1%));
  display:grid; place-items:center; box-shadow:0 0 60px -10px rgba(167,139,250,.6);
}}
.ring .inner {{
  width:140px; height:140px; border-radius:50%; background:#0C0C24;
  display:grid; place-items:center;
}}
.ring .digit {{
  font-family:'Sora',sans-serif; font-weight:800; font-size:5rem; line-height:1;
  background:linear-gradient(135deg,#fff,{VIOLET}); -webkit-background-clip:text;
  background-clip:text; color:transparent;
}}
.meta .label {{ font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:#8D8AC0; }}
.meta .conf {{ font-family:'Sora',sans-serif; font-size:2.6rem; font-weight:700; color:#fff; }}
.pill {{
  display:inline-block; margin-top:.4rem; padding:.3rem .8rem; border-radius:999px;
  font-size:.85rem; font-weight:600;
}}
.pill.high {{ background:rgba(52,211,153,.12); color:#6EE7B7; border:1px solid rgba(52,211,153,.35); }}
.pill.mid  {{ background:rgba(251,191,36,.12); color:#FCD34D; border:1px solid rgba(251,191,36,.35); }}
.pill.low  {{ background:rgba(248,113,113,.12); color:#FCA5A5; border:1px solid rgba(248,113,113,.35); }}

.top3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.7rem; margin:1.4rem 0 .6rem; }}
.top3 div {{
  background:rgba(255,255,255,.03); border:1px solid #24244A; border-radius:14px;
  padding:.7rem .9rem;
}}
.top3 .r {{ font-size:.75rem; color:#8D8AC0; text-transform:uppercase; letter-spacing:.12em; }}
.top3 .d {{ font-family:'Sora',sans-serif; font-size:1.5rem; font-weight:700; color:#fff; }}
.top3 .v {{ color:{CYAN}; font-size:.9rem; }}

.empty {{
  text-align:center; padding:3.5rem 1rem; color:#8D8AC0; border:1.5px dashed #2E2E60;
  border-radius:18px;
}}
.empty .big {{ font-size:3.2rem; font-family:'Sora',sans-serif; color:#3A3A70; }}
.footer {{ text-align:center; color:#6E6BA0; font-size:.85rem; padding:2rem 0 .5rem; }}
</style>
"""


@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)


def list_samples():
    if not os.path.isdir(SAMPLES_DIR):
        return []
    return sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))


def preprocess_mnist_style(img_array):
    """Crop, resize to 20x20, center in 28x28 — MNIST-style."""
    if img_array.ndim == 3:
        img = img_array.max(axis=2)  # works for any stroke color
    else:
        img = img_array

    img = img.astype("float32")

    # Invert if dark digit on light background
    if img.mean() > 127:
        img = 255.0 - img

    mask = img > 50
    if not mask.any():
        return None

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = img[rmin:rmax + 1, cmin:cmax + 1]

    pil = Image.fromarray(cropped.astype("uint8")).resize((20, 20), Image.LANCZOS)
    resized = np.array(pil, dtype="float32")

    out = np.zeros((28, 28), dtype="float32")
    out[4:24, 4:24] = resized
    return out / 255.0


def predict(model, img_28x28):
    x = img_28x28.reshape(1, 28, 28, 1)
    proba = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(proba))
    return pred, float(proba[pred]), proba


# ------------------------------------------------------------- rendering --
def render_hero():
    st.html(
        """
        <div class="hero">
          <span class="eyebrow">CodeAlpha · Machine Learning</span>
          <h1>Handwritten digit recognition</h1>
          <p>Draw a digit, upload an image or pick a sample. A convolutional neural
             network reads it in milliseconds.</p>
          <div class="chips">
            <span class="chip"><b>99.31%</b> test accuracy</span>
            <span class="chip"><b>CNN</b> · TensorFlow / Keras</span>
            <span class="chip"><b>MNIST</b> · 70,000 images</span>
          </div>
        </div>
        """
    )


def probability_chart(proba, pred):
    df = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probability": proba,
        "Status": ["Predicted" if i == pred else "Other" for i in range(10)],
    })
    base = alt.Chart(df).encode(
        x=alt.X("Digit:N", sort=None, axis=alt.Axis(labelAngle=0, title=None, labelFontSize=13)),
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1.12]),
                axis=alt.Axis(format="%", title=None, tickCount=4, values=[0, .25, .5, .75, 1])),
    )
    bars = base.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=26).encode(
        color=alt.Color("Status:N", scale=alt.Scale(domain=["Predicted", "Other"],
                                                    range=[VIOLET, MUTED]), legend=None),
        tooltip=[alt.Tooltip("Digit:N"), alt.Tooltip("Probability:Q", format=".2%")],
    )
    labels = base.transform_filter(alt.datum.Status == "Predicted").mark_text(
        dy=-10, color=CYAN, fontWeight="bold", fontSize=13
    ).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + labels).properties(height=230)


def render_result(pred, conf, proba, processed_img):
    if conf >= 0.9:
        level, text = "high", "High confidence"
    elif conf >= 0.6:
        level, text = "mid", "Medium confidence"
    else:
        level, text = "low", "Low confidence"

    top3 = np.argsort(proba)[::-1][:3]
    top3_html = "".join(
        f'<div><div class="r">#{i + 1}</div><div class="d">{d}</div>'
        f'<div class="v">{proba[d]:.1%}</div></div>'
        for i, d in enumerate(top3)
    )

    st.html(
        f"""
        <div class="result">
          <div class="ring" style="--p:{conf * 100:.1f}">
            <div class="inner"><span class="digit">{pred}</span></div>
          </div>
          <div class="meta">
            <div class="label">Prediction</div>
            <div class="conf">{conf:.2%}</div>
            <span class="pill {level}">{text}</span>
          </div>
        </div>
        <div class="top3">{top3_html}</div>
        """
    )

    st.altair_chart(probability_chart(proba, pred),
                    alt="Predicted probability for each digit from 0 to 9")

    with st.expander("What the network sees", icon=":material/visibility:"):
        st.image(processed_img, width=140, clamp=True, alt="28×28 image as seen by the CNN")
        st.caption("The input is cropped, resized to 20×20 and centered in a 28×28 frame, like MNIST.")


def render_empty():
    st.html(
        """
        <div class="empty">
          <div class="big">?</div>
          <div>Waiting for a digit…<br>Draw one, upload an image or pick a sample.</div>
        </div>
        """
    )


def clear_canvas():
    st.session_state.canvas_id += 1


# ------------------------------------------------------------------ app --
def main():
    st.session_state.setdefault("canvas_id", 0)
    st.html(STYLES)
    render_hero()

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Expected file: `{MODEL_PATH}`\n\n"
            "Train the model first: `cd src && python train.py`",
            icon=":material/error:",
            title="Model not found",
        )
        return

    model = load_trained_model()
    left, right = st.columns([1, 1.15], gap="large")

    processed = None
    with left:
        with st.container(key="card_input"):
            st.subheader("Input", icon=":material/gesture:")
            modes = {
                "draw": ":material/brush: Draw",
                "upload": ":material/upload: Upload",
                "sample": ":material/photo_library: Samples",
            }
            mode = st.segmented_control(
                "Input mode",
                list(modes),
                format_func=modes.get,
                default="draw",
                required=True,
                label_visibility="collapsed",
                key="mode",
                width="stretch",
            )

            if mode == "draw":
                if not CANVAS_AVAILABLE:
                    st.error(
                        "Install it with `pip install streamlit-drawable-canvas`, "
                        "or use the Upload mode.",
                        icon=":material/error:",
                        title="Canvas unavailable",
                    )
                else:
                    stroke = st.session_state.get("stroke", 22)
                    with st.container(key="canvas_wrap", horizontal_alignment="center"):
                        canvas_result = st_canvas(
                            fill_color="rgba(255, 255, 255, 1)",
                            stroke_width=stroke,
                            stroke_color="#E0E7FF",
                            background_color="#05051A",
                            height=320,
                            width=320,
                            drawing_mode="freedraw",
                            return_image_data=True,
                            key=f"canvas_{st.session_state.canvas_id}",
                        )
                    with st.container(horizontal=True, vertical_alignment="bottom"):
                        st.slider("Stroke width", 10, 35, 22, key="stroke")
                        st.button("Clear", icon=":material/restart_alt:", key="clear",
                                  on_click=clear_canvas, type="primary")
                    if canvas_result.image_data is not None:
                        processed = preprocess_mnist_style(canvas_result.image_data[:, :, :3])

            elif mode == "upload":
                uploaded = st.file_uploader(
                    "Choose an image (PNG/JPG)", type=["png", "jpg", "jpeg"]
                )
                if uploaded is not None:
                    pil = Image.open(uploaded).convert("L")
                    st.image(pil, width=180, alt="Uploaded image")
                    processed = preprocess_mnist_style(np.array(pil, dtype="float32"))
                    if processed is None:
                        st.warning("Could not detect a digit. Try a clearer image.",
                                   icon=":material/warning:")

            else:
                samples = list_samples()
                if not samples:
                    st.caption("No samples found in the `samples/` folder.")
                else:
                    choice = st.pills(
                        "Pick a sample",
                        samples,
                        format_func=lambda f: f"Sample {samples.index(f) + 1}",
                        default=samples[0],
                        key="sample",
                    )
                    if choice:
                        pil = Image.open(os.path.join(SAMPLES_DIR, choice)).convert("L")
                        st.image(pil, width=180, alt="Sample image")
                        processed = preprocess_mnist_style(np.array(pil, dtype="float32"))

            st.caption(":material/lightbulb: Draw one centered digit with a thick, continuous stroke.")

    with right:
        with st.container(key="card_result"):
            st.subheader("Result", icon=":material/auto_awesome:")
            if processed is None:
                render_empty()
            else:
                pred, conf, proba = predict(model, processed)
                render_result(pred, conf, proba, processed)

    st.html('<div class="footer">CodeAlpha ML Internship · Sawadogo Noé</div>')


if __name__ == "__main__":
    main()

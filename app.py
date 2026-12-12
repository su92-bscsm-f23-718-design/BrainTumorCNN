        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@st.cache_resource
def load_model(model_path: str):
    model = BrainTumorCNN2(num_classes=NUM_CLASSES, in_ch=1)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

st.title("🧠 Brain Tumor MRI Classification")
st.write(
    "Upload a brain MRI image to obtain a prediction from the "
    "**BrainTumorCNN2** model."
)
st.info(
    "Research/educational demonstration only. This tool is not a medical "
    "device and must not be used to diagnose, rule out, or guide treatment "
    "for a brain tumor. Consult a qualified medical professional."
)

with st.expander("Project resources", expanded=False):
    st.markdown(
        "- [Training notebook](https://colab.research.google.com/drive/1ksTU-mtjx4IQbXMhgtfbR8lPdNrH8FqO?usp=sharing)"
    )
    st.markdown(
        "- [Project presentation](https://docs.google.com/presentation/d/1CrfZKb7vePldhDfCws43kLoxc_5i9P5l/edit?usp=sharing&ouid=106677175245015609627&rtpof=true&sd=true)"
    )
    st.markdown(
        "- [Project report](https://docs.google.com/document/d/1jpXunTKQg1dlX7CUQt_72i7pRbjFbUCC/edit?usp=sharing&ouid=106677175245015609627&rtpof=true&sd=true)"
    )
    st.markdown(
        "- [Dataset](https://drive.google.com/drive/folders/148ZBQ10l52CKS4InKJ5GyKW88cf-VIHm?usp=sharing)"
    )
    st.markdown(
        "- [GitHub repository](https://github.com/su92-bscsm-f23-718-design/BrainTumorCNN)"
    )

if len(CLASS_NAMES) != NUM_CLASSES:
    st.error(
        "CLASS_NAMES must contain exactly four comma-separated labels. "
        "Set it to the exact order printed by train_dataset.classes in your notebook."
    )
    st.stop()

if not MODEL_PATH.is_file():
    st.error(
        f"Model weights were not found at `{MODEL_PATH}`. "
        "Place `BrainTumorCNN2_best.pth` beside app.py, or set MODEL_PATH."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload MRI image",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
    help="Use an MRI image similar to the images used to train the model.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI image", use_container_width=True)

        if st.button("Classify MRI", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                model = load_model(str(MODEL_PATH))
                tensor = preprocess(image).unsqueeze(0).to(DEVICE)

                with torch.inference_mode():
                    logits = model(tensor)
                    probabilities = torch.softmax(logits, dim=1)[0].cpu()

                predicted_index = int(torch.argmax(probabilities).item())
                predicted_label = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index].item())

            st.subheader("Model prediction")
            st.success(f"Predicted class: **{predicted_label}**")
            st.metric("Model confidence", f"{confidence:.2%}")

            st.subheader("Class probabilities")
            for label, probability in zip(CLASS_NAMES, probabilities.tolist()):
                st.write(f"**{label}** — {probability:.2%}")
                st.progress(float(probability))

            st.caption(
                "Confidence is the model's softmax score, not a measure of "
                "clinical certainty or diagnostic accuracy."
            )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")

st.divider()
st.caption("BrainTumorCNN project · PyTorch · Streamlit")

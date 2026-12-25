import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

device = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, device=device)
facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

def faces_and_embeddings(rgb):
    """Return (boxes, embeddings) for every face in an RGB image."""
    boxes, _ = mtcnn.detect(rgb)
    if boxes is None:
        return [], []
    faces = mtcnn.extract(rgb, boxes, None)
    with torch.no_grad():
        emb = facenet(faces.to(device)).cpu().numpy()
    return boxes, emb

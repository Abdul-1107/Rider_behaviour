import os
import shutil
import random

def split_dataset(img_dir, lbl_dir, out_dir, split=0.8):
    imgs = os.listdir(img_dir)
    random.shuffle(imgs)

    split_idx = int(len(imgs) * split)

    for i, img in enumerate(imgs):
        subset = "train" if i < split_idx else "val"

        img_src = os.path.join(img_dir, img)
        lbl_src = os.path.join(lbl_dir, img.replace(".jpg", ".txt"))

        img_dst = os.path.join(out_dir, "images", subset, img)
        lbl_dst = os.path.join(out_dir, "labels", subset, img.replace(".jpg", ".txt"))

        os.makedirs(os.path.dirname(img_dst), exist_ok=True)
        os.makedirs(os.path.dirname(lbl_dst), exist_ok=True)

        shutil.copy(img_src, img_dst)
        shutil.copy(lbl_src, lbl_dst)
from text_generation_utils import *
import os, sys
from tqdm import tqdm

prefix = "_val"  # "_16to20"  # <part name>, see below.
root_ = "/home/bomiao/Documents/dataset/PoseEst/coco2017"  # root path for <any folder>
img_root = "{}/images_annotation2_vis{}".format(root_, prefix)
anno_txt1 = "{}/GPT-Annos/referring_hard_case_4human{}.txt".format(root_, prefix)
anno_txt2 = "{}/GPT-Annos/referring_hard_case_4human_obj{}.txt".format(root_, prefix)
anno_txt3 = "{}/GPT-Annos/referring_hard_case_4human_comprehend{}.txt".format(root_, prefix)
save_file = "{}/GPT-Annos/referring_hard_case_4human_manual{}.txt".format(root_, prefix)
if not os.path.exists(save_file):
    os.system("touch " + save_file)
blackiids_ = "{}/GPT-Annos/hard_case_4human_val_blacklist.txt".format(root_)

def load_anno(txt, exclude=None, begin=0):
    # add already labeled in round 1
    blackiids = set()
    # with open(blackiids_, 'r') as file:
    #     for line in file:
    #         blackiids.add(line.strip())
    data = []
    with open(txt, 'r') as file:
        for idx_, line in enumerate(file):
            if idx_ < begin:
                continue
            d = line.strip().split("===")
            img, text = d[0], d[1]
            if img.split('@')[0] in blackiids:
                continue
            if exclude is not None and img in exclude:
                continue
            data.append(line.strip())
    return data


# 1st round manual annotation (show img/obj/compred annotations)
human_rectify_trigger = False
if human_rectify_trigger:
    # load already labeled imgs
    labeled_imgs = set()
    with open(save_file, 'r') as file:
        for idx_, line in enumerate(file):
            img = line.strip().split("===")[0]
            labeled_imgs.add(img)

    # load init anno to label (make sure 3 annotation txt are consistent)
    start_index = 0
    a1, a2, a3 = load_anno(anno_txt1, exclude=labeled_imgs, begin=start_index), load_anno(anno_txt2, exclude=labeled_imgs, begin=start_index), load_anno(anno_txt3, exclude=labeled_imgs, begin=start_index)
    data = a1+a2+a3
    assert len(a1) == len(a2) == len(a3), '{}/{}/{}'.format(len(a1), len(a2), len(a3))
    image_texts = dict()
    for line in data:
        img, text = line.strip().split("===")
        image_texts[img] = image_texts.get(img, []) + [text]
    for k, v in image_texts.items():
        assert len(v) == 3, "init error {}/{}".format(k, len(v))
    print("Data number to be label: {}.".format(len(image_texts)))

    # manual anno
    app = ImageTextReviewerV2(image_texts, log_path=save_file, img_root=img_root)
    app.mainloop()

# 2nd round manual annotation (re-check 1st round annotations)
human_check_trigger = False
if human_check_trigger:
    img_root = "/home/bomiao/Documents/dataset/PoseEst/coco2017/images_annotation2"
    save_file = "/home/bomiao/Documents/dataset/PoseEst/coco2017/referring_hard_case_4human_manual_all_clean.txt"

    # load ref obj gpt anno
    ref_file = "/home/bomiao/Documents/dataset/PoseEst/coco2017/GPT-Annos/referring_hard_case_4human_obj.txt"
    ref_data = {}
    with open(ref_file, 'r') as file:
        for idx_, line in enumerate(file):
            d = line.strip().split("===")
            if len(d) == 2:
                ref_data[d[0]] = d[1]

    # load init anno to label
    data = sorted(load_anno(save_file, exclude=None, begin=0))
    print("num of data : {}".format(len(data)))

    image_texts = dict()
    start_index = 0  # to 2280
    for idx, line in enumerate(data):#[:11500]):
        if idx < start_index:
            continue
        if len(line.strip().split("===")) != 3:
            print(line)
            continue
        img, text, label = line.strip().split("===")
        # select target labels
        if label == "0":
            continue
        # if 'image' in text[:10] or 'blur' in text[:10] or 'figure' in text[:10]:
        image_texts[img] = [text, label, idx]
    for k, v in image_texts.items():
        assert len(v) == 3, "init error {}/{}".format(k, len(v))
    print("Data number to be label: {}.".format(len(image_texts)))

    # manual anno
    app = ImageTextReviewerCheck(image_texts, log_path=save_file, img_root=img_root, ref_data=ref_data)
    app.mainloop()

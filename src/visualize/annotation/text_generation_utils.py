import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk
import pickle
import os
from tkinter import Entry, Text, Button
import tkinter.font as tkFont
import torch
import numpy as np


class ImageTextReviewer(tk.Tk):
    def __init__(self, pairs, log_path=None, log_start_index=0):
        super().__init__()

        self.pairs = pairs
        self.current_index = 0
        self.log_start_index = log_start_index
        self.create_widgets()
        self.display_current_pair()
        self.log_path = log_path

    def create_widgets(self):
        # Create a label for the image
        self.image_label = tk.Label(self)
        self.image_label.pack(side=tk.LEFT)

        # Create a label for the text
        # self.text_label = tk.Label(self, text="", font=('Arial', 12))
        # self.text_label.pack(side=tk.RIGHT)

        # Create a text area for entering text
        self.text_entry = Text(self, height=7, width=50)
        self.text_entry.pack(side=tk.RIGHT)

        button_font = tkFont.Font(family="Arial", size=32)
        # Create "Good" and "Bad" buttons
        self.good_button = Button(self, text="Good", font=button_font, command=self.on_good_button_click, width=7, height=4)
        self.good_button.pack(side=tk.RIGHT)

        self.bad_button = Button(self, text="Bad", font=button_font, command=self.on_bad_button_click, width=7, height=4)
        self.bad_button.pack(side=tk.RIGHT)

        self.del_button = Button(self, text="Delete", font=button_font, command=self.on_del_button_click, width=7, height=4)
        self.del_button.pack(side=tk.RIGHT)

    def display_current_pair(self):
        if self.current_index < len(self.pairs):
            image_path, text = self.pairs[self.current_index]
            print("Starting index {}... with text: \n {}.".format(self.current_index + self.log_start_index, text))

            image = Image.open(image_path)
            coef = 1.2
            image = image.resize((int(640*coef), int(480*coef)))

            # Add the text to the image
            # chinese = self.translator.translate(text, dest="zh-CN")
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype("/home/bomiao/Documents/Arial.ttf", 36)
            text_width, text_height = draw.textsize(text, font)
            x = (image.width - text_width) / 2
            y = image.height - text_height - 20  # Adjust the position as needed
            draw.text((x, y), text, fill="orange", font=font)

            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo

            # Display text
            # self.text_label.config(text=text)
            #
            # Clear the text entry area
            self.text_entry.delete('1.0', tk.END)

    def on_good_button_click(self):
        entered_text = self.text_entry.get('1.0', tk.END).strip()

        # record results
        img, text = self.pairs[self.current_index]
        record_text = "===".join([img.split('/')[-1], text, "2", entered_text]) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}...".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_bad_button_click(self):
        entered_text = self.text_entry.get('1.0', tk.END).strip()

        # record results
        img, text = self.pairs[self.current_index]
        record_text = "===".join([img.split('/')[-1], text, "1", entered_text]) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}...".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()


    def on_del_button_click(self):
        entered_text = self.text_entry.get('1.0', tk.END).strip()

        # record results
        img, text = self.pairs[self.current_index]
        record_text = "===".join([img.split('/')[-1], text, "0", entered_text]) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}...".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

def enlarge_box_eval(Boxes, r=0.):
    boxes_h = Boxes[:, 3] - Boxes[:, 1]
    boxes_w = Boxes[:, 2] - Boxes[:, 0]

    Boxes[:, 0] -= r * boxes_w / 2
    Boxes[:, 1] -= r * boxes_h / 2
    Boxes[:, 2] += r * boxes_w / 2
    Boxes[:, 3] += r * boxes_h / 2
    return Boxes



# Create a function to update the displayed sentence


class ImageTextReviewerV2(tk.Tk):
    def __init__(self, pairs, log_path=None, img_root=""):
        super().__init__()
        self.img_root = img_root
        self.pairs = pairs
        self.keys = sorted(pairs.keys())
        self.current_index = 0
        self.create_widgets()
        self.display_current_pair()
        self.log_path = log_path

    def create_widgets(self):
        # Create a label for the image
        self.image_label = tk.Label(self)
        self.image_label.pack(side=tk.TOP)

        # Create a label for the text
        # self.text_label = tk.Label(self, text="", font=('Arial', 12))
        # self.text_label.pack(side=tk.RIGHT)

        # Create a text area for entering text
        self.text_entry = Text(self, height=5, width=30, font=tkFont.Font(family="Arial", size=20))
        self.text_entry.pack(side=tk.RIGHT)

        button_font = tkFont.Font(family="Arial", size=24)
        # Create buttons
        self.rect_button = Button(self, text="Rectify", font=button_font, command=self.on_rectify_button_click, width=6, height=4)
        self.rect_button.pack(side=tk.RIGHT)

        self.del_button = Button(self, text="Delete", font=button_font, command=self.on_del_button_click, width=6, height=4)
        self.del_button.pack(side=tk.RIGHT)

        self.opt3_button = Button(self, text="Opt3", font=button_font, command=self.on_opt3_button_click, width=6, height=2)#, width=15, height=4)
        self.opt3_button.pack(side=tk.BOTTOM)

        self.opt2_button = Button(self, text="Opt2", font=button_font, command=self.on_opt2_button_click, width=6, height=2)#, width=15, height=4)
        self.opt2_button.pack(side=tk.BOTTOM)

        self.opt1_button = Button(self, text="Opt1", font=button_font, command=self.on_opt1_button_click, width=6, height=2)#, width=15, height=4)
        self.opt1_button.pack(side=tk.BOTTOM)

    def display_current_pair(self):
        if self.current_index < len(self.keys):
            image_name, texts = self.keys[self.current_index], self.pairs[self.keys[self.current_index]]
            image_path = os.path.join(self.img_root, image_name)
            print("Start index {}/{}: {}.".format(self.current_index, len(self.keys), image_name))
            # text: 1->global-local  2->local  3->combined
            # chinese = [self.translator.translate(x, dest="zh-CN").text for x in texts]
            print("1: {}\n2: {}\n3: {}".format(texts[0], texts[1], texts[2]))
            # print("1: {}\n2: {}\n3: {}".format(chinese[0], chinese[1], chinese[2]))

            # Display text
            # self.opt1_button.config(text="1. "+texts[0])
            # self.opt2_button.config(text="2. "+texts[1])
            # self.opt3_button.config(text="3. "+texts[2])
            # Clear the text entry area
            self.text_entry.delete('1.0', tk.END)

            image = Image.open(image_path)
            coef = 1.4
            image = image.resize((int(640*coef), int(320*coef)))
            # ************* Add the text to the image
            # # chinese = self.translator.translate(text, dest="zh-CN")
            # draw = ImageDraw.Draw(image)
            # font = ImageFont.truetype("/home/bomiao/Documents/Arial.ttf", 36)
            # text_width, text_height = draw.textsize(text, font)
            # x = (image.width - text_width) / 2
            # y = image.height - text_height - 20  # Adjust the position as needed
            # draw.text((x, y), text, fill="orange", font=font)\
            # *************
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo

    def on_rectify_button_click(self):
        entered_text = self.text_entry.get('1.0', tk.END).strip()

        # record results
        img = self.keys[self.current_index]
        record_text = "===".join([img, entered_text, '2']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_del_button_click(self):
        # record results
        img = self.keys[self.current_index]
        record_text = "===".join([img, "None", '0']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_opt1_button_click(self):
        # record results
        img = self.keys[self.current_index]
        text = self.pairs[img][0]
        record_text = "===".join([img, text, '1']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_opt2_button_click(self):
        # record results
        img = self.keys[self.current_index]
        text = self.pairs[img][1]
        record_text = "===".join([img, text, '1']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_opt3_button_click(self):
        # record results
        img = self.keys[self.current_index]
        text = self.pairs[img][2]
        record_text = "===".join([img, text, '1']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()


class ImageTextReviewerCheck(tk.Tk):
    def __init__(self, pairs, log_path=None, img_root="", ref_data=None):
        super().__init__()
        self.img_root = img_root
        self.pairs = pairs
        self.keys = sorted(pairs.keys())
        self.ref_data = ref_data
        self.current_index = 0
        self.create_widgets()
        self.display_current_pair()
        self.log_path = log_path

    def create_widgets(self):
        # Create a label for the image
        self.image_label = tk.Label(self)
        self.image_label.pack(side=tk.TOP)

        # Create a text area for entering text
        self.text_entry = Text(self, height=5, width=30, font=tkFont.Font(family="Arial", size=20))
        self.text_entry.pack(side=tk.RIGHT)

        button_font = tkFont.Font(family="Arial", size=24)
        # Create buttons
        self.rectify_button = Button(self, text="Rectify", font=button_font, command=self.on_rectify_button_click, width=6, height=4)
        self.rectify_button.pack(side=tk.RIGHT)
        # Del
        self.del_button = Button(self, text="Delete", font=button_font, command=self.on_del_button_click, width=6, height=4)
        self.del_button.pack(side=tk.RIGHT)

        self.next_button = Button(self, text="Next", font=button_font, command=self.on_next_button_click, width=6, height=4)
        self.next_button.pack(side=tk.RIGHT)
        self.bind("<Right>", self.on_next_button_click)

        self.prev_button = Button(self, text="Prev", font=button_font, command=self.on_prev_button_click, width=6, height=4)
        self.prev_button.pack(side=tk.RIGHT)
        self.bind("<Left>", self.on_prev_button_click)

    def display_current_pair(self):
        if self.current_index < len(self.keys):
            image_name, texts = self.keys[self.current_index], self.pairs[self.keys[self.current_index]]
            image_path = os.path.join(self.img_root, image_name)
            print("Start index {}/{}: {}.".format(self.current_index, len(self.keys), image_name))
            # print("Reference GPT Obj Anno: {}".format(self.ref_data[image_name]))
            # text: 1->global-local  2->local  3->combined
            # chinese = self.translator.translate(texts[0], dest="zh-CN").text if texts[0] != "None" else "None"
            print("1: {} label:{} idx:{}".format(texts[0], texts[1], texts[2]))
            # print("1: {} label:{} idx:{}".format(chinese, texts[1], texts[2]))
            # Clear the text entry area
            self.text_entry.delete('1.0', tk.END)

            image = Image.open(image_path)
            # coef = 1.4
            # image = image.resize((int(640*coef), int(320*coef)))
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo

    def on_next_button_click(self, event=None):
        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_prev_button_click(self, event=None):
        # You can perform actions with the entered text
        self.current_index -= 1
        self.display_current_pair()

    def on_rectify_button_click(self):
        entered_text = self.text_entry.get('1.0', tk.END).strip()

        # update results
        img = self.keys[self.current_index]
        os.system("grep -v {} {} > {}".format(img, self.log_path, self.log_path+"_bak"))  # del prev
        os.system("mv {} {}".format(self.log_path+"_bak", self.log_path))
        record_text = "===".join([img, entered_text, '2']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

    def on_del_button_click(self):
        # update results
        img = self.keys[self.current_index]
        os.system("grep -v {} {} > {}".format(img, self.log_path, self.log_path+"_bak"))  # del prev
        os.system("mv {} {}".format(self.log_path+"_bak", self.log_path))
        record_text = "===".join([img, "None", '0']) + '\n'
        with open(self.log_path, 'a') as file:
            file.write(record_text)
        print("Logged {}\n".format(record_text))

        # You can perform actions with the entered text
        self.current_index += 1
        self.display_current_pair()

# ********************** Get target txt
# import os, sys
# import shutil
#
# def get_target_txtdata(inp, oup, index=[0,1]):
#     with open(inp, 'r') as input_file:
#         lines = input_file.readlines()
#     with open(oup, 'w') as output_file:
#         for line in lines[index[0]:index[1]]:
#             output_file.write(line)
#     print("Finished {}.".format(index))
#
# def get_target_imgs(inp):
#     res = set()
#     with open(inp, 'r') as input_file:
#         lines = input_file.readlines()
#         for line in lines:
#             img = line.strip().split("===")[0]
#             res.add(img)
#     return res
#
# txt1 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/GPT-Annos/referring_hard_case_4human.txt"
# txt2 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/GPT-Annos/referring_hard_case_4human_obj.txt"
# txt3 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/GPT-Annos/referring_hard_case_4human_comprehend.txt"
# src_img = "/home/bomiao/Documents/dataset/PoseEst/coco2017/images_annotation2"
#
# prefix, s_, e_ = "9to11.5", 9000, 11500
# tar_txt1 = txt1.replace(".txt", "_{}.txt".format(prefix))
# tar_txt2 = txt2.replace(".txt", "_{}.txt".format(prefix))
# tar_txt3 = txt3.replace(".txt", "_{}.txt".format(prefix))
# tar_img = src_img.replace("images_annotation2", "images_annotation2_{}".format(prefix))
# os.makedirs(tar_img, exist_ok=True)
#
# get_target_txtdata(txt1, tar_txt1, index=[s_, e_])
# get_target_txtdata(txt2, tar_txt2, index=[s_, e_])
# get_target_txtdata(txt3, tar_txt3, index=[s_, e_])
#
# res = get_target_imgs(tar_txt1)
# for r in res:
#     shutil.copy(os.path.join(src_img, r), os.path.join(tar_img, r))
#
# res2 = set(os.listdir(tar_img))
# assert res == res2, 'errrror.'
# print("Finished")
# **********************

# ********************** check correctness
# def read_txt(inp):
#     res = set()
#     with open(inp, 'r') as input_file:
#         lines = input_file.readlines()
#         for line in lines:
#             res.add(line.strip().split("===")[0])
#     return res
#
# prefix = "9to11.5"
# p = "/home/bomiao/Documents/dataset/PoseEst/coco2017/annotation_Feng/images_annotation2_{}".format(prefix)
# f1 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/annotation_Feng/referring_hard_case_4human_{}.txt".format(prefix)
# f2 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/annotation_Feng/referring_hard_case_4human_obj_{}.txt".format(prefix)
# f3 = "/home/bomiao/Documents/dataset/PoseEst/coco2017/annotation_Feng/referring_hard_case_4human_comprehend_{}.txt".format(prefix)
#
# pp = set(os.listdir(p))
# ff1 = read_txt(f1)
# ff2 = read_txt(f2)
# ff3 = read_txt(f3)
# assert pp == ff1 == ff2 == ff3, 'error'
# print("Finished.")
# **********************


# ********************** check folder intersection
# def read_txt(inp):
#     res = set()
#     with open(inp, 'r') as input_file:
#         lines = input_file.readlines()
#         for line in lines:
#             res.add(line.strip().split("===")[0])
#     return res
#
# root = "/home/bomiao/Documents/dataset/PoseEst/coco2017"
# data = ["0to4", "4to8", "8to12", "12to16", "16to20"]
# res = []
# for d in data:
#     res += list(read_txt(os.path.join(root, d, "referring_hard_case_4human_{}.txt".format(d))))
#
# print("Total num: {}".format(len(res)))
# **********************


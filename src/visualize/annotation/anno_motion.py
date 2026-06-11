from tkinter import *
from tkinter.filedialog import askopenfile
from tkVideoPlayer import TkinterVideo

import os
import json
import joblib

class MotionPlayer:
    def __init__(self, master):
        
        
        # omomo part
        
        self.video_dir = './output/omomo_output'
        self.anno_dir = './output/omomo_text_anno'
        
        self.file_list_file = os.path.join(self.video_dir, 'list.p')
        
        if not os.path.exists(self.file_list_file):
            print('New File List file will be created !!!!!!!!!!!!!')
            self.file_list = list(os.listdir(self.video_dir))
            self.file_list = [filename for filename in self.file_list if '.mp4' in filename]
            joblib.dump(self.file_list, self.file_list_file)
            
        else:
            print('Loading File List file will be created !!!!!!!!!!!!!')
            self.file_list = joblib.load(self.file_list_file)
        
        
        
        self.master = master
        self.master.title("Annotation for Missing Motion")
        self.master.geometry("1000x750")
        self.master.config(bg="grey")

        self.lbl1 = Label(self.master, text="Motion Player", bg="blue",
                          fg="white", font="none 24 bold")
        self.lbl1.config(anchor=CENTER)
        self.lbl1.pack()

        

        self.videoplayer = None
        self.filename = None

        self.create_buttons()
        self.create_text_box()
        
        
    def create_buttons(self):
        # self.open_btn = Button(self.master, text='Open', command=self.open_file)
        # self.open_btn.pack(side=TOP, pady=2)
        


        self.play_btn = Button(self.master, text='Play', command=self.play_file)
        self.play_btn.pack(side=TOP, pady=2)

        self.stop_btn = Button(self.master, text='Pause', command=self.pause_file)
        self.stop_btn.pack(side=TOP, pady=2)

        # self.loop_cb = Checkbutton(self.master, text="Loop Play", variable=self.loop_play)
        # self.loop_cb.pack(side=TOP, pady=2)
        
        self.next_btn = Button(self.master, text='Next', command=self.play_next)
        self.next_btn.pack(side='right', pady=2)

        self.prev_btn = Button(self.master, text='Prev', command=self.play_prev)
        self.prev_btn.pack(side='left', pady=2)
        
        self.prev_null_btn = Button(self.master, text='Prev Null', command=self.play_prev_null)
        self.prev_null_btn.place(relx=0.0, rely=0.8)
        self.prev_btn.pack(padx=5)
        
        self.next_null_btn = Button(self.master, text='Next Null', command=self.play_next_null)
        self.next_null_btn.place(relx=0.9, rely=0.8)
        self.next_btn.pack(padx=5)

        self.filename = os.path.join(self.video_dir, self.file_list[0])
        
        if self.filename is not None:
            self.videoplayer = TkinterVideo(master=self.master, scaled=True, keep_aspect=False)
            self.videoplayer.load(self.filename)
            self.videoplayer.pack(expand=True, fill="both")
            self.videoplayer.play()
            
        self.save_btn = Button(self.master, text='Save', command=self.save_text)
        self.save_btn.pack(side=BOTTOM, pady=2)

        
    
    

    def create_text_box(self):
        self.text_box = Text(self.master, font=("Arial",11), width=50, height=5)
        self.text_box.place(relx=0.5, rely=1.0, anchor=CENTER)
        self.text_box.config(width=50)
        self.text_box.pack(ipady=20, ipadx=20)
        
        self.text_file_name = os.path.join(
            self.anno_dir, os.path.basename(self.filename)[:-4] + '.json'
        )
        
        self.text_box.insert(END, self.get_text())
        

    def play_index(self, index):
        self.videoplayer.destroy()
        
        self.videoplayer = None
                        
        self.filename = self.file_list[(index) % len(self.file_list)]
        self.filename = os.path.join(self.video_dir, self.filename)
        print('new file name================', self.file_list.index(os.path.basename(self.filename)), '================')
        print('new file name-----------------', self.filename, '-------------------')
        
        self.videoplayer = TkinterVideo(master=self.master, scaled=True, keep_aspect=False)
        self.videoplayer.load(self.filename)
        self.videoplayer.pack(expand=True, fill="both")
        self.videoplayer.play()
        
        self.text_box.destroy()
        self.create_text_box()

    def play_next(self):
                
        self.filename = os.path.basename(self.filename)
        
        index = self.file_list.index(self.filename) + 1
        self.play_index(index=index)
    
    def play_prev(self):
        
        self.filename = os.path.basename(self.filename)
        
        index = self.file_list.index(self.filename) - 1
        self.play_index(index=index)

    def play_next_null(self):
        current_index = self.file_list.index(os.path.basename(self.filename))
        
        next_null_index = current_index
        for i in range(current_index, len(self.file_list)):
            filename = os.path.join(self.anno_dir, self.file_list[i][:-4] + '.json')
            if (not os.path.exists(filename)):
                next_null_index = i
                break
            else:
                with open(filename, 'r') as f:
                    text = list(dict(json.load(f)).values())[0]
                
                if text == '':
                    next_null_index = i
                    break
                else:
                    continue
                
        print('Next null id is', next_null_index)
        
        self.play_index(next_null_index)
        
    def play_prev_null(self):
        current_index = self.file_list.index(os.path.basename(self.filename))
        
        prev_null_index = current_index
        for i in range(current_index, 0, -1):
            filename = os.path.join(self.anno_dir, self.file_list[i][:-4] + '.json')
            if (not os.path.exists(filename)):
                prev_null_index = i
                break
            else:
                with open(filename, 'r') as f:
                    text = list(dict(json.load(f)).values())[0]
                
                if text == '':
                    prev_null_index = i
                    break
                else:
                    continue
        print('Prev null id is', prev_null_index)
        self.play_index(prev_null_index)

    def play_file(self):
        if self.videoplayer:
            self.videoplayer.play()


    def pause_file(self):
        if self.videoplayer:
            self.videoplayer.pause()


    def run(self):
        # self.videoplayer.bind('<<Ended>>', self.videoplayer.play)
        self.master.mainloop()


    def save_text(self):
        text = self.text_box.get('1.0', END)
        motion_name = os.path.basename(self.filename)[:-4]
        with open(self.text_file_name, "w") as f:
            json.dump({motion_name: text}, f)
        print('Saved to', motion_name)
        
    
    def get_text(self):
        if not os.path.exists(self.text_file_name):
            return ''
        else:
            with open(self.text_file_name, "r") as f:
                text = list(dict(json.load(f)).values())[0]
            return text
            

def main():
    root = Tk()
    app = MotionPlayer(root)
    app.run()

if __name__ == "__main__":
    main()


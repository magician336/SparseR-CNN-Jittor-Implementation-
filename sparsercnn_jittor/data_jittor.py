import os
import numpy as np
import jittor as jt
from jittor.dataset import Dataset
from PIL import Image
import xml.etree.ElementTree as ET

class JittorVOCDataset(Dataset):
    def __init__(self, root, year="2007", image_set="trainval", batch_size=1, shuffle=False):
        super().__init__()
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.root = root
        
        possible_roots = [
            self.root,
            os.path.join(self.root, "VOCdevkit", f"VOC{year}"),
            os.path.join(self.root, f"VOC{year}"),
            os.path.join(self.root, "VOCdevkit", "VOC2007"), # Fallback to 2007
        ]
        
        found_root = None
        for r in possible_roots:
            if os.path.exists(os.path.join(r, "ImageSets")):
                found_root = r
                break
        
        if found_root:
            self.root = found_root
        else:
            import glob
            res = glob.glob(os.path.join(self.root, "**/ImageSets/Main"), recursive=True)
            if res:
                self.root = os.path.dirname(os.path.dirname(res[0]))

        self.img_dir = os.path.join(self.root, "JPEGImages")
        self.ann_dir = os.path.join(self.root, "Annotations")
        self.split_file = os.path.join(self.root, "ImageSets", "Main", f"{image_set}.txt")
        
        if not os.path.exists(self.split_file):
            raise FileNotFoundError(f"VOC split file not found: {self.split_file}")
            
        with open(self.split_file, "r") as f:
            self.ids = [line.strip() for line in f.readlines() if line.strip()]

        self.class_to_idx = {
            'aeroplane': 0, 'bicycle': 1, 'bird': 2, 'boat': 3, 'bottle': 4, 'bus': 5, 'car': 6, 'cat': 7,
            'chair': 8, 'cow': 9, 'diningtable': 10, 'dog': 11, 'horse': 12, 'motorbike': 13, 'person': 14,
            'pottedplant': 15, 'sheep': 16, 'sofa': 17, 'train': 18, 'tvmonitor': 19
        }
        self.total_len = len(self.ids)
        self.set_attrs(batch_size=batch_size, shuffle=shuffle)

    def __len__(self):
        return self.total_len

    def _parse_xml(self, node):
        voc_dict = {}
        children = list(node)
        if children:
            def add_child(tag, val):
                if tag in voc_dict:
                    if not isinstance(voc_dict[tag], list):
                        voc_dict[tag] = [voc_dict[tag]]
                    voc_dict[tag].append(val)
                else:
                    voc_dict[tag] = val

            for child in children:
                res = self._parse_xml(child)
                add_child(child.tag, res)
        else:
            voc_dict = node.text
        return voc_dict

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        ann_path = os.path.join(self.ann_dir, f"{img_id}.xml")
        
        img = Image.open(img_path).convert("RGB")
        tree = ET.parse(ann_path)
        root_node = tree.getroot()
        target = {root_node.tag: self._parse_xml(root_node)}
        
        img = np.array(img).astype('float32') / 255.0
        # HWC -> CHW
        img = img.transpose(2, 0, 1)
            
        anno = target['annotation']
        
        boxes = []
        labels = []
        
        if 'object' in anno:
            objects = anno['object']
            if not isinstance(objects, list):
                objects = [objects]
            for obj in objects:
                name = obj['name']
                if name not in self.class_to_idx: continue
                label = self.class_to_idx[name]
                bndbox = obj['bndbox']
                xmin = float(bndbox['xmin']) - 1
                ymin = float(bndbox['ymin']) - 1
                xmax = float(bndbox['xmax']) - 1
                ymax = float(bndbox['ymax']) - 1
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)
        
        if len(boxes) == 0:
            boxes = np.zeros((0, 4), dtype='float32')
            labels = np.zeros((0,), dtype='int64')
        else:
            boxes = np.array(boxes, dtype='float32')
            labels = np.array(labels, dtype='int64')
            
        target_dict = {
            "boxes": boxes,
            "labels": labels
        }
        
        return img, target_dict

    def collate_batch(self, batch):
        imgs = [i[0] for i in batch]
        targets = [i[1] for i in batch]
        return imgs, targets

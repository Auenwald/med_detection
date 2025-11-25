from busi_dataset import *


dataset = BUSIDataset('busi')




for i in range(100):
    img, mask = dataset.__getitem__(i)



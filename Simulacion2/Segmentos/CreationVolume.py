# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 15:38:57 2026

@author: Segula
"""

import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage import morphology, exposure
import cv2

vertebre = rgb2gray(np.array(cv2.imread('Os_procesada.png'))
sponge = rgb2gray(np.array(cv2.imread('Sponge_procesada.png'))


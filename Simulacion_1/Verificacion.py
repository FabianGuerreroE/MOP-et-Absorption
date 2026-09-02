# -*- coding: utf-8 -*-
"""
Created on Thu Jun  4 13:29:42 2026

@author: Fabian
"""
import pmcx, numpy, scipy, sklearn, mne, matplotlib
print("pmcx     :", pmcx.__version__)
print("matplotlib  :", matplotlib.__version__)
print("numpy    :", numpy.__version__)
print("scipy    :", scipy.__version__)
print("sklearn  :", sklearn.__version__)
print("mne      :", mne.__version__)

# Verificar GPU NVIDIA
pmcx.gpuinfo()

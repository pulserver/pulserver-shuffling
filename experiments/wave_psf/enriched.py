"""Use the programmed sequence table for MRD conversion, independent of simulated imperfections."""

import sys

import numpy as np
from acquisitions import P, SequenceTable, enrich_acquisition, ismrmrd

for code in sys.argv[1:] or "gpfm":
    tab = SequenceTable.read(P / (code + "0.seq"))
    for mode in "01":
        key = code + mode
        d = np.load(P / (key + ".npz"))
        arr = d["data"]
        for i, line in enumerate(arr):
            a = ismrmrd.Acquisition.from_array(line.copy())
            enrich_acquisition(a, tab, i)
            arr[i] = a.data
        np.save(P / (key + "_mrd.npy"), arr)

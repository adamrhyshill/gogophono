import numpy as np
import pandas as pd

## Count number of atoms in POSCAR
num_atoms = 5

conv_df = pd.read_csv("../examples/Conv.csv")
conv_df_kpoints = conv_df.loc[conv_df["Cutoff [eV]"] == 400]
conv_df_kpoint_const = conv_df_kpoints["p_ext [kbar]"].iloc[-1]
conv_df_kpoint_vol = conv_df_kpoints["p_ext [kbar]"]
conv_df_kpoints = conv_df_kpoint_vol - conv_df_kpoint_const
## some code for deciding threshold
## then select k points and make KPOINTS file

max_cut = conv_df["Cutoff [eV]"].max()
min_kx = conv_df["nk_1"].min()
min_ky = conv_df["nk_2"].min()
min_kz = conv_df["nk_3"].min()

conv_df_cutoff = conv_df[
    (conv_df["nk_1"] == min_kx)
    & (conv_df["nk_2"] == min_ky)
    & (conv_df["nk_3"] == min_kz)
]

conv_df_cutoff_const = conv_df.loc[conv_df["Cutoff [eV]"] == max_cut]
cutoff_value = conv_df_cutoff_const["E_0 [eV]"].values
conv_df_subtracted = ((conv_df_cutoff["E_0 [eV]"] - cutoff_value) * 1000) / num_atoms

## code to find below threshold
## make INCAR

print(conv_df_kpoints)
print(conv_df_cutoff)
print(conv_df_subtracted)

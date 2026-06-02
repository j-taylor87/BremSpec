# BremSpec
Interactive Bremsstrahlung X-ray Spectrum Visualiser built using Streamlit and attenuation data from NIST XCOM.

https://bremspec.streamlit.app/

https://physics.nist.gov/PhysRefData/Xcom/html/xcom1.html

## What is the Bremsstrahlung spectrum?
Bremsstrahlung means "braking radiation" in German, and the spectrum is named so for the X-rays that are produced when electrons strike a target.
The incident, negatively charged electrons interact with the nuclei of the target, causing the electrons to decelerate or "brake".
This loss in electron kinetic energy is converted into X-rays (conservation of energy), which are then used for imaging.
Read more here: https://en.wikipedia.org/wiki/Bremsstrahlung

## How to use
Select an X-ray imaging modality (General X-ray, Mammography, Fluoroscopy, CT), an anode target material, filter materials, and technique factors (kV, mA, ms) to see how these affect the shape of the Bremsstrahlung X-ray spectrum.
The characteristic X-rays of the target material, the effective/mean/median/peak beam energy, and the half-value layer (HVL) can also be displayed.
The relative area under the curve (AUC), representing the total beam intensity across all available energies (either relative to the maximum kV of the modality or the selected kV), is displayed in the top-right corner of the plot.
Attenuation and transmission overlays show how each filter material absorbs the beam, including absorption (K-) edges.

## How to run
Install the dependencies and launch the Streamlit app:

```
pip install -r requirements.txt
streamlit run main.py
```

The app then opens in your browser at http://localhost:8501.

## Physics model
The continuous Bremsstrahlung continuum is modelled with **Kramers' law**, in which the energy flux at photon energy E is proportional to Z·(E_max − E) up to the tube voltage E_max. The spectrum is normalised to the maximum-technique, unfiltered case on the same energy grid, so a max-kV, max-mAs, no-filter spectrum integrates to 100% in the AUC calculation.

Kramers' law as used here is a **bare-target, first-order approximation**: it does not account for inherent filtration or self-attenuation within the anode, so the very low-energy tail is over-represented relative to a real tube. (The `2*pi*c` factor in the flux expression is a cosmetic constant that cancels in the normalisation.)

Characteristic peaks for W, Rh, and Mo targets are added on top of the continuum at their tabulated K-line energies. Filter transmission is computed from NIST XCOM mass attenuation coefficients via the Beer–Lambert law, exp(−(μ/ρ)·ρ·t).

# Obiectiv licenta
Dezvoltarea unui serious game cu rol de triaj preliminar si evaluarea abilitatiilor motrii fine. Jocul estimeaza probabilitatea unor anomalii motroii specifice PD.
# Miscarii relevante
Am folosit cateva teste din MDS-UPDRS Part III: pronație-supinație, închidere/deschidere pumn, finger tapping. 
MDS-UPDRS Part III contine 18 teste relevante insa o parte dintre acestea nu se pot contoriza cu un webcam sau calculato (toe tapping, expression eigidity, speech, gait, etc)
# Ce folosesc
- Webcam: Finger tapping, Hand clenching.
Metrici relevante: viteza, sequence effect, asimitria bilaterala
- Senzor IMU: Tremor de repaus/postural, pronatie/supinatia antebrat.
Metrici relevante: analiza spectrului de frecventa (4-6hz si 8-12hz), viteza unghiulara maxima, jerkiness-ul miscarii.

# Articole
- Quantifying Slowness in Parkinson Disease Using a Serious Game( https://pmc.ncbi.nlm.nih.gov/articles/PMC12935423/pdf/games-v14-e79463.pdf )

Este cel mai similar articol cu lucrarea mea de licenta, folosesc aceleasi miscari si folosesc aceleasi miscarii

- Screening for Parkinson’s disease using “computer vision” (https://pmc.ncbi.nlm.nih.gov/articles/PMC12342252/)

Din acest articol am gasit Google mediapipe pentru urmarirea degetelor si a palmei si am vazut ca este posibil sa detectez bradykinesia cu un webcam. Insa in acest studiu s-a folosit doar finger tapping.

- Machine Learning in the Parkinson’s disease smartwatch (PADS) dataset (https://www.researchgate.net/publication/377205193_Machine_Learning_in_the_Parkinson's_disease_smartwatch_PADS_dataset)
Din ce am observat nu este suficient sa calculez doar metrici ci trebuie si o intrepretare. Dataorita faptului ca nu am cunostiinte de udne pot obtine date specifice m-am gandit ca as putea face anomaly detection dar as avea nevoie de niste date sanatoase. In plus cam acesta este studiul de la care mi-am dat seama ca nu pto avea un diagnostic complet ci ar fi mai bine sa fac triaj. Poate diferentia pacientii sanatosi care nu sufera de PD cu acuratete de 91% dar daca pacienti sufera de alte tulburari motorii atunci acuratetea poate diferentia PD 72%.



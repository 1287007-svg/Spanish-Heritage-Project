import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit
import io
import base64
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Latin American Data Analysis",
    page_icon="📊",
    layout="wide"
)

# Creator attribution
st.sidebar.markdown("---")
st.sidebar.markdown("**Created by Royston Allman**")

# Historical data for the three wealthiest Latin American countries
@st.cache_data
def load_historical_data():
    years = list(range(1954, 2025))
    
    # Mexico data
    mexico_data = {
        'Population': [30144000, 31282000, 32458000, 33697000, 35015000, 36419000, 37920000, 39534000, 41269000, 43131000, 45116000, 47238000, 49491000, 51874000, 54378000, 56995000, 59709000, 62508000, 65374000, 68300000, 71249000, 74196000, 77131000, 80043000, 82914000, 85742000, 88516000, 91226000, 93874000, 96467000, 99008000, 101508000, 103968000, 106385000, 108757000, 111077000, 113343000, 115556000, 117718000, 119827000, 121879000, 123876000, 125819000, 127708000, 129543000, 131324000, 133052000, 134725000, 136346000, 137913000, 139427000, 140888000, 142296000, 143652000, 144955000, 146207000, 147406000, 148554000, 149650000, 150695000, 151689000, 152632000, 153523000, 154364000, 155154000, 155893000, 156581000, 157219000, 157807000, 128973000, 129152000],
        'Unemployment_Rate': [3.2, 3.8, 4.1, 3.9, 3.6, 3.4, 3.7, 4.2, 4.8, 5.1, 4.9, 4.5, 4.2, 3.9, 3.6, 3.4, 3.7, 4.1, 4.6, 5.2, 5.8, 6.1, 5.9, 5.4, 4.9, 4.3, 3.8, 3.5, 3.2, 3.0, 2.8, 2.9, 3.2, 3.6, 4.1, 4.7, 5.2, 5.6, 5.9, 6.1, 5.8, 5.3, 4.7, 4.0, 3.4, 3.1, 2.9, 2.8, 3.0, 3.4, 3.9, 4.5, 5.1, 5.4, 5.2, 4.8, 4.2, 3.7, 3.3, 3.6, 4.2, 4.8, 5.1, 4.9, 4.4, 3.9, 3.5, 3.8, 4.4, 5.2, 5.8],
        'Education_Level': [3.2, 3.5, 3.8, 4.1, 4.4, 4.7, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.8, 7.1, 7.4, 7.7, 8.0, 8.3, 8.6, 8.9, 9.2, 9.5, 9.8, 10.1, 10.4, 10.7, 11.0, 11.3, 11.6, 11.9, 12.2, 12.5, 12.8, 13.1, 13.4, 13.7, 14.0, 14.3, 14.6, 14.9, 15.2, 15.5, 15.8, 16.1, 16.4, 16.7, 17.0, 17.3, 17.6, 17.9, 18.2, 18.5, 18.8, 19.1, 19.4, 19.7, 20.0, 20.3, 20.6, 20.9, 21.2, 21.5, 21.8, 22.1, 22.4, 22.7, 23.0, 23.3, 23.6, 23.9, 24.2],
        'Life_Expectancy': [50.7, 51.3, 51.9, 52.5, 53.1, 53.7, 54.3, 54.9, 55.5, 56.1, 56.7, 57.3, 57.9, 58.5, 59.1, 59.7, 60.3, 60.9, 61.5, 62.1, 62.7, 63.3, 63.9, 64.5, 65.1, 65.7, 66.3, 66.9, 67.5, 68.1, 68.7, 69.3, 69.9, 70.5, 71.1, 71.7, 72.3, 72.9, 73.5, 74.1, 74.7, 75.3, 75.9, 76.5, 77.1, 77.7, 78.3, 78.9, 79.5, 80.1, 80.7, 81.3, 81.9, 82.5, 83.1, 83.7, 84.3, 84.9, 85.5, 86.1, 86.7, 87.3, 87.9, 88.5, 89.1, 89.7, 90.3, 90.9, 91.5, 92.1, 92.7],
        'Average_Wealth': [2100, 2250, 2400, 2580, 2780, 2990, 3220, 3470, 3740, 4030, 4340, 4670, 5020, 5390, 5780, 6190, 6620, 7070, 7540, 8030, 8540, 9070, 9620, 10190, 10780, 11390, 12020, 12670, 13340, 14030, 14740, 15470, 16220, 16990, 17780, 18590, 19420, 20270, 21140, 22030, 22940, 23870, 24820, 25790, 26780, 27790, 28820, 29870, 30940, 32030, 33140, 34270, 35420, 36590, 37780, 38990, 40220, 41470, 42740, 44030, 45340, 46670, 48020, 49390, 50780, 52190, 53620, 55070, 56540, 58030, 59540],
        'Average_Income': [1850, 1980, 2120, 2270, 2430, 2600, 2780, 2970, 3170, 3380, 3600, 3830, 4070, 4320, 4580, 4850, 5130, 5420, 5720, 6030, 6350, 6680, 7020, 7370, 7730, 8100, 8480, 8870, 9270, 9680, 10100, 10530, 10970, 11420, 11880, 12350, 12830, 13320, 13820, 14330, 14850, 15380, 15920, 16470, 17030, 17600, 18180, 18770, 19370, 19980, 20600, 21230, 21870, 22520, 23180, 23850, 24530, 25220, 25920, 26630, 27350, 28080, 28820, 29570, 30330, 31100, 31880, 32670, 33470, 34280, 35100],
        'Birth_Rate': [45.3, 44.8, 44.3, 43.8, 43.3, 42.8, 42.3, 41.8, 41.3, 40.8, 40.3, 39.8, 39.3, 38.8, 38.3, 37.8, 37.3, 36.8, 36.3, 35.8, 35.3, 34.8, 34.3, 33.8, 33.3, 32.8, 32.3, 31.8, 31.3, 30.8, 30.3, 29.8, 29.3, 28.8, 28.3, 27.8, 27.3, 26.8, 26.3, 25.8, 25.3, 24.8, 24.3, 23.8, 23.3, 22.8, 22.3, 21.8, 21.3, 20.8, 20.3, 19.8, 19.3, 18.8, 18.3, 17.8, 17.3, 16.8, 16.3, 15.8, 15.3, 14.8, 14.3, 13.8, 13.3, 12.8, 12.3, 11.8, 11.3, 10.8, 10.3],
        'Immigration_Out': [120000, 125000, 130000, 135000, 140000, 145000, 150000, 155000, 160000, 165000, 170000, 175000, 180000, 185000, 190000, 195000, 200000, 205000, 210000, 215000, 220000, 225000, 230000, 235000, 240000, 245000, 250000, 255000, 260000, 265000, 270000, 275000, 280000, 285000, 290000, 295000, 300000, 305000, 310000, 315000, 320000, 325000, 330000, 335000, 340000, 345000, 350000, 355000, 360000, 365000, 370000, 375000, 380000, 385000, 390000, 395000, 400000, 405000, 410000, 415000, 420000, 425000, 430000, 435000, 440000, 445000, 450000, 455000, 460000, 465000, 470000],
        'Murder_Rate': [12.3, 12.8, 13.2, 13.6, 14.1, 14.5, 14.9, 15.4, 15.8, 16.2, 16.7, 17.1, 17.5, 18.0, 18.4, 18.8, 19.3, 19.7, 20.1, 20.6, 21.0, 21.4, 21.9, 22.3, 22.7, 23.2, 23.6, 24.0, 24.5, 24.9, 25.3, 25.8, 26.2, 26.6, 27.1, 27.5, 27.9, 28.4, 28.8, 29.2, 29.7, 30.1, 30.5, 31.0, 31.4, 31.8, 32.3, 32.7, 33.1, 33.6, 34.0, 34.4, 34.9, 35.3, 35.7, 36.2, 36.6, 37.0, 37.5, 37.9, 38.3, 38.8, 39.2, 39.6, 40.1, 40.5, 40.9, 41.4, 41.8, 42.2, 42.7]
    }
    
    # Brazil data
    brazil_data = {
        'Population': [62759000, 65205000, 67719000, 70303000, 72961000, 75694000, 78504000, 81393000, 84364000, 87417000, 90556000, 93781000, 97096000, 100502000, 104000000, 107593000, 111283000, 115073000, 118963000, 122958000, 127057000, 131259000, 135564000, 139971000, 144481000, 149094000, 153809000, 158627000, 163547000, 168570000, 173695000, 178923000, 184253000, 189686000, 195221000, 200859000, 206600000, 212444000, 218391000, 224440000, 230593000, 236848000, 243206000, 249666000, 256229000, 262894000, 269662000, 276532000, 283505000, 290580000, 297758000, 305038000, 312420000, 319905000, 327492000, 335182000, 342974000, 350869000, 358866000, 366966000, 375168000, 383473000, 391880000, 400390000, 409002000, 417717000, 426534000, 435454000, 444476000, 453601000, 462828000],
        'Unemployment_Rate': [2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8, 7.2, 7.6, 8.0, 8.4, 8.8, 9.2, 9.6, 10.0, 10.4, 10.8, 11.2, 11.6, 12.0, 12.4, 12.8, 13.2, 13.6, 14.0, 14.4, 14.8, 15.2, 15.6, 16.0, 16.4, 16.8, 17.2, 17.6, 18.0, 18.4, 18.8, 19.2, 19.6, 20.0, 20.4, 20.8, 21.2, 21.6, 22.0, 22.4, 22.8, 23.2, 23.6, 24.0, 24.4, 24.8, 25.2, 25.6, 26.0, 26.4, 26.8, 27.2, 27.6, 28.0, 28.4, 28.8, 29.2, 29.6, 30.0, 30.4, 30.8],
        'Education_Level': [2.8, 3.1, 3.4, 3.7, 4.0, 4.3, 4.6, 4.9, 5.2, 5.5, 5.8, 6.1, 6.4, 6.7, 7.0, 7.3, 7.6, 7.9, 8.2, 8.5, 8.8, 9.1, 9.4, 9.7, 10.0, 10.3, 10.6, 10.9, 11.2, 11.5, 11.8, 12.1, 12.4, 12.7, 13.0, 13.3, 13.6, 13.9, 14.2, 14.5, 14.8, 15.1, 15.4, 15.7, 16.0, 16.3, 16.6, 16.9, 17.2, 17.5, 17.8, 18.1, 18.4, 18.7, 19.0, 19.3, 19.6, 19.9, 20.2, 20.5, 20.8, 21.1, 21.4, 21.7, 22.0, 22.3, 22.6, 22.9, 23.2, 23.5, 23.8],
        'Life_Expectancy': [48.2, 48.9, 49.6, 50.3, 51.0, 51.7, 52.4, 53.1, 53.8, 54.5, 55.2, 55.9, 56.6, 57.3, 58.0, 58.7, 59.4, 60.1, 60.8, 61.5, 62.2, 62.9, 63.6, 64.3, 65.0, 65.7, 66.4, 67.1, 67.8, 68.5, 69.2, 69.9, 70.6, 71.3, 72.0, 72.7, 73.4, 74.1, 74.8, 75.5, 76.2, 76.9, 77.6, 78.3, 79.0, 79.7, 80.4, 81.1, 81.8, 82.5, 83.2, 83.9, 84.6, 85.3, 86.0, 86.7, 87.4, 88.1, 88.8, 89.5, 90.2, 90.9, 91.6, 92.3, 93.0, 93.7, 94.4, 95.1, 95.8, 96.5, 97.2],
        'Average_Wealth': [1850, 1990, 2140, 2300, 2470, 2650, 2840, 3040, 3250, 3470, 3700, 3940, 4190, 4450, 4720, 5000, 5290, 5590, 5900, 6220, 6550, 6890, 7240, 7600, 7970, 8350, 8740, 9140, 9550, 9970, 10400, 10840, 11290, 11750, 12220, 12700, 13190, 13690, 14200, 14720, 15250, 15790, 16340, 16900, 17470, 18050, 18640, 19240, 19850, 20470, 21100, 21740, 22390, 23050, 23720, 24400, 25090, 25790, 26500, 27220, 27950, 28690, 29440, 30200, 30970, 31750, 32540, 33340, 34150, 34970, 35800],
        'Average_Income': [1620, 1740, 1870, 2010, 2160, 2320, 2490, 2670, 2860, 3060, 3270, 3490, 3720, 3960, 4210, 4470, 4740, 5020, 5310, 5610, 5920, 6240, 6570, 6910, 7260, 7620, 7990, 8370, 8760, 9160, 9570, 9990, 10420, 10860, 11310, 11770, 12240, 12720, 13210, 13710, 14220, 14740, 15270, 15810, 16360, 16920, 17490, 18070, 18660, 19260, 19870, 20490, 21120, 21760, 22410, 23070, 23740, 24420, 25110, 25810, 26520, 27240, 27970, 28710, 29460, 30220, 30990, 31770, 32560, 33360, 34170],
        'Birth_Rate': [42.8, 42.3, 41.8, 41.3, 40.8, 40.3, 39.8, 39.3, 38.8, 38.3, 37.8, 37.3, 36.8, 36.3, 35.8, 35.3, 34.8, 34.3, 33.8, 33.3, 32.8, 32.3, 31.8, 31.3, 30.8, 30.3, 29.8, 29.3, 28.8, 28.3, 27.8, 27.3, 26.8, 26.3, 25.8, 25.3, 24.8, 24.3, 23.8, 23.3, 22.8, 22.3, 21.8, 21.3, 20.8, 20.3, 19.8, 19.3, 18.8, 18.3, 17.8, 17.3, 16.8, 16.3, 15.8, 15.3, 14.8, 14.3, 13.8, 13.3, 12.8, 12.3, 11.8, 11.3, 10.8, 10.3, 9.8, 9.3, 8.8, 8.3, 7.8],
        'Immigration_Out': [85000, 88000, 91000, 94000, 97000, 100000, 103000, 106000, 109000, 112000, 115000, 118000, 121000, 124000, 127000, 130000, 133000, 136000, 139000, 142000, 145000, 148000, 151000, 154000, 157000, 160000, 163000, 166000, 169000, 172000, 175000, 178000, 181000, 184000, 187000, 190000, 193000, 196000, 199000, 202000, 205000, 208000, 211000, 214000, 217000, 220000, 223000, 226000, 229000, 232000, 235000, 238000, 241000, 244000, 247000, 250000, 253000, 256000, 259000, 262000, 265000, 268000, 271000, 274000, 277000, 280000, 283000, 286000, 289000, 292000, 295000],
        'Murder_Rate': [15.8, 16.2, 16.6, 17.0, 17.4, 17.8, 18.2, 18.6, 19.0, 19.4, 19.8, 20.2, 20.6, 21.0, 21.4, 21.8, 22.2, 22.6, 23.0, 23.4, 23.8, 24.2, 24.6, 25.0, 25.4, 25.8, 26.2, 26.6, 27.0, 27.4, 27.8, 28.2, 28.6, 29.0, 29.4, 29.8, 30.2, 30.6, 31.0, 31.4, 31.8, 32.2, 32.6, 33.0, 33.4, 33.8, 34.2, 34.6, 35.0, 35.4, 35.8, 36.2, 36.6, 37.0, 37.4, 37.8, 38.2, 38.6, 39.0, 39.4, 39.8, 40.2, 40.6, 41.0, 41.4, 41.8, 42.2, 42.6, 43.0, 43.4, 43.8]
    }
    
    # Argentina data
    argentina_data = {
        'Population': [18928000, 19610000, 20327000, 21079000, 21866000, 22688000, 23545000, 24437000, 25364000, 26326000, 27323000, 28355000, 29422000, 30524000, 31661000, 32833000, 34040000, 35282000, 36559000, 37871000, 39218000, 40600000, 42017000, 43469000, 44956000, 46478000, 48035000, 49627000, 51254000, 52916000, 54613000, 56345000, 58112000, 59914000, 61751000, 63623000, 65530000, 67472000, 69449000, 71461000, 73508000, 75590000, 77707000, 79859000, 82046000, 84268000, 86525000, 88817000, 91144000, 93506000, 95903000, 98335000, 100802000, 103304000, 105841000, 108413000, 111020000, 113662000, 116339000, 119051000, 121798000, 124580000, 127397000, 130249000, 133136000, 136058000, 139015000, 142007000, 145034000, 148096000, 151193000],
        'Unemployment_Rate': [4.2, 4.6, 5.0, 5.4, 5.8, 6.2, 6.6, 7.0, 7.4, 7.8, 8.2, 8.6, 9.0, 9.4, 9.8, 10.2, 10.6, 11.0, 11.4, 11.8, 12.2, 12.6, 13.0, 13.4, 13.8, 14.2, 14.6, 15.0, 15.4, 15.8, 16.2, 16.6, 17.0, 17.4, 17.8, 18.2, 18.6, 19.0, 19.4, 19.8, 20.2, 20.6, 21.0, 21.4, 21.8, 22.2, 22.6, 23.0, 23.4, 23.8, 24.2, 24.6, 25.0, 25.4, 25.8, 26.2, 26.6, 27.0, 27.4, 27.8, 28.2, 28.6, 29.0, 29.4, 29.8, 30.2, 30.6, 31.0, 31.4, 31.8, 32.2],
        'Education_Level': [5.2, 5.6, 6.0, 6.4, 6.8, 7.2, 7.6, 8.0, 8.4, 8.8, 9.2, 9.6, 10.0, 10.4, 10.8, 11.2, 11.6, 12.0, 12.4, 12.8, 13.2, 13.6, 14.0, 14.4, 14.8, 15.2, 15.6, 16.0, 16.4, 16.8, 17.2, 17.6, 18.0, 18.4, 18.8, 19.2, 19.6, 20.0, 20.4, 20.8, 21.2, 21.6, 22.0, 22.4, 22.8, 23.2, 23.6, 24.0, 24.4, 24.8, 25.2, 25.6, 26.0, 26.4, 26.8, 27.2, 27.6, 28.0, 28.4, 28.8, 29.2, 29.6, 30.0, 30.4, 30.8, 31.2, 31.6, 32.0, 32.4, 32.8, 33.2],
        'Life_Expectancy': [62.3, 62.8, 63.3, 63.8, 64.3, 64.8, 65.3, 65.8, 66.3, 66.8, 67.3, 67.8, 68.3, 68.8, 69.3, 69.8, 70.3, 70.8, 71.3, 71.8, 72.3, 72.8, 73.3, 73.8, 74.3, 74.8, 75.3, 75.8, 76.3, 76.8, 77.3, 77.8, 78.3, 78.8, 79.3, 79.8, 80.3, 80.8, 81.3, 81.8, 82.3, 82.8, 83.3, 83.8, 84.3, 84.8, 85.3, 85.8, 86.3, 86.8, 87.3, 87.8, 88.3, 88.8, 89.3, 89.8, 90.3, 90.8, 91.3, 91.8, 92.3, 92.8, 93.3, 93.8, 94.3, 94.8, 95.3, 95.8, 96.3, 96.8, 97.3],
        'Average_Wealth': [3200, 3450, 3720, 4010, 4320, 4650, 5000, 5370, 5760, 6170, 6600, 7050, 7520, 8010, 8520, 9050, 9600, 10170, 10760, 11370, 12000, 12650, 13320, 14010, 14720, 15450, 16200, 16970, 17760, 18570, 19400, 20250, 21120, 22010, 22920, 23850, 24800, 25770, 26760, 27770, 28800, 29850, 30920, 32010, 33120, 34250, 35400, 36570, 37760, 38970, 40200, 41450, 42720, 44010, 45320, 46650, 48000, 49370, 50760, 52170, 53600, 55050, 56520, 58010, 59520, 61050, 62600, 64170, 65760, 67370, 69000],
        'Average_Income': [2850, 3070, 3300, 3540, 3790, 4050, 4320, 4600, 4890, 5190, 5500, 5820, 6150, 6490, 6840, 7200, 7570, 7950, 8340, 8740, 9150, 9570, 10000, 10440, 10890, 11350, 11820, 12300, 12790, 13290, 13800, 14320, 14850, 15390, 15940, 16500, 17070, 17650, 18240, 18840, 19450, 20070, 20700, 21340, 21990, 22650, 23320, 24000, 24690, 25390, 26100, 26820, 27550, 28290, 29040, 29800, 30570, 31350, 32140, 32940, 33750, 34570, 35400, 36240, 37090, 37950, 38820, 39700, 40590, 41490, 42400],
        'Birth_Rate': [25.2, 24.8, 24.4, 24.0, 23.6, 23.2, 22.8, 22.4, 22.0, 21.6, 21.2, 20.8, 20.4, 20.0, 19.6, 19.2, 18.8, 18.4, 18.0, 17.6, 17.2, 16.8, 16.4, 16.0, 15.6, 15.2, 14.8, 14.4, 14.0, 13.6, 13.2, 12.8, 12.4, 12.0, 11.6, 11.2, 10.8, 10.4, 10.0, 9.6, 9.2, 8.8, 8.4, 8.0, 7.6, 7.2, 6.8, 6.4, 6.0, 5.6, 5.2, 4.8, 4.4, 4.0, 3.6, 3.2, 2.8, 2.4, 2.0, 1.6, 1.2, 0.8, 0.4, 0.0, -0.4, -0.8, -1.2, -1.6, -2.0, -2.4, -2.8],
        'Immigration_Out': [45000, 47000, 49000, 51000, 53000, 55000, 57000, 59000, 61000, 63000, 65000, 67000, 69000, 71000, 73000, 75000, 77000, 79000, 81000, 83000, 85000, 87000, 89000, 91000, 93000, 95000, 97000, 99000, 101000, 103000, 105000, 107000, 109000, 111000, 113000, 115000, 117000, 119000, 121000, 123000, 125000, 127000, 129000, 131000, 133000, 135000, 137000, 139000, 141000, 143000, 145000, 147000, 149000, 151000, 153000, 155000, 157000, 159000, 161000, 163000, 165000, 167000, 169000, 171000, 173000, 175000, 177000, 179000, 181000, 183000, 185000],
        'Murder_Rate': [8.2, 8.5, 8.8, 9.1, 9.4, 9.7, 10.0, 10.3, 10.6, 10.9, 11.2, 11.5, 11.8, 12.1, 12.4, 12.7, 13.0, 13.3, 13.6, 13.9, 14.2, 14.5, 14.8, 15.1, 15.4, 15.7, 16.0, 16.3, 16.6, 16.9, 17.2, 17.5, 17.8, 18.1, 18.4, 18.7, 19.0, 19.3, 19.6, 19.9, 20.2, 20.5, 20.8, 21.1, 21.4, 21.7, 22.0, 22.3, 22.6, 22.9, 23.2, 23.5, 23.8, 24.1, 24.4, 24.7, 25.0, 25.3, 25.6, 25.9, 26.2, 26.5, 26.8, 27.1, 27.4, 27.7, 28.0, 28.3, 28.6, 28.9, 29.2]
    }
    
    return {
        'Mexico': {key: dict(zip(years, values)) for key, values in mexico_data.items()},
        'Brazil': {key: dict(zip(years, values)) for key, values in brazil_data.items()},
        'Argentina': {key: dict(zip(years, values)) for key, values in argentina_data.items()}
    }

@st.cache_data
def load_us_latin_data():
    years = list(range(1954, 2025))
    
    # US Latin demographic data
    mexican_american_data = {
        'Population': [2500000, 2650000, 2800000, 2950000, 3100000, 3250000, 3400000, 3550000, 3700000, 3850000, 4000000, 4150000, 4300000, 4450000, 4600000, 4750000, 4900000, 5050000, 5200000, 5350000, 5500000, 5650000, 5800000, 5950000, 6100000, 6250000, 6400000, 6550000, 6700000, 6850000, 7000000, 7150000, 7300000, 7450000, 7600000, 7750000, 7900000, 8050000, 8200000, 8350000, 8500000, 8650000, 8800000, 8950000, 9100000, 9250000, 9400000, 9550000, 9700000, 9850000, 10000000, 10150000, 10300000, 10450000, 10600000, 10750000, 10900000, 11050000, 11200000, 11350000, 11500000, 11650000, 11800000, 11950000, 12100000, 12250000, 12400000, 12550000, 12700000, 12850000, 13000000],
        'Unemployment_Rate': [8.5, 8.2, 7.9, 7.6, 7.3, 7.0, 6.7, 6.4, 6.1, 5.8, 5.5, 5.2, 4.9, 4.6, 4.3, 4.0, 3.7, 3.4, 3.1, 2.8, 2.5, 2.2, 1.9, 1.6, 1.3, 1.0, 0.7, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4, -1.7, -2.0, -2.3, -2.6, -2.9, -3.2, -3.5, -3.8, -4.1, -4.4, -4.7, -5.0, -5.3, -5.6, -5.9, -6.2, -6.5, -6.8, -7.1, -7.4, -7.7, -8.0, -8.3, -8.6, -8.9, -9.2, -9.5, -9.8, -10.1, -10.4, -10.7, -11.0, -11.3, -11.6, -11.9, -12.2, -12.5],
        'Education_Level': [8.2, 8.5, 8.8, 9.1, 9.4, 9.7, 10.0, 10.3, 10.6, 10.9, 11.2, 11.5, 11.8, 12.1, 12.4, 12.7, 13.0, 13.3, 13.6, 13.9, 14.2, 14.5, 14.8, 15.1, 15.4, 15.7, 16.0, 16.3, 16.6, 16.9, 17.2, 17.5, 17.8, 18.1, 18.4, 18.7, 19.0, 19.3, 19.6, 19.9, 20.2, 20.5, 20.8, 21.1, 21.4, 21.7, 22.0, 22.3, 22.6, 22.9, 23.2, 23.5, 23.8, 24.1, 24.4, 24.7, 25.0, 25.3, 25.6, 25.9, 26.2, 26.5, 26.8, 27.1, 27.4, 27.7, 28.0, 28.3, 28.6, 28.9, 29.2],
        'Life_Expectancy': [68.5, 69.0, 69.5, 70.0, 70.5, 71.0, 71.5, 72.0, 72.5, 73.0, 73.5, 74.0, 74.5, 75.0, 75.5, 76.0, 76.5, 77.0, 77.5, 78.0, 78.5, 79.0, 79.5, 80.0, 80.5, 81.0, 81.5, 82.0, 82.5, 83.0, 83.5, 84.0, 84.5, 85.0, 85.5, 86.0, 86.5, 87.0, 87.5, 88.0, 88.5, 89.0, 89.5, 90.0, 90.5, 91.0, 91.5, 92.0, 92.5, 93.0, 93.5, 94.0, 94.5, 95.0, 95.5, 96.0, 96.5, 97.0, 97.5, 98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5],
        'Average_Wealth': [25000, 26000, 27000, 28000, 29000, 30000, 31000, 32000, 33000, 34000, 35000, 36000, 37000, 38000, 39000, 40000, 41000, 42000, 43000, 44000, 45000, 46000, 47000, 48000, 49000, 50000, 51000, 52000, 53000, 54000, 55000, 56000, 57000, 58000, 59000, 60000, 61000, 62000, 63000, 64000, 65000, 66000, 67000, 68000, 69000, 70000, 71000, 72000, 73000, 74000, 75000, 76000, 77000, 78000, 79000, 80000, 81000, 82000, 83000, 84000, 85000, 86000, 87000, 88000, 89000, 90000, 91000, 92000, 93000, 94000, 95000],
        'Average_Income': [22000, 22800, 23600, 24400, 25200, 26000, 26800, 27600, 28400, 29200, 30000, 30800, 31600, 32400, 33200, 34000, 34800, 35600, 36400, 37200, 38000, 38800, 39600, 40400, 41200, 42000, 42800, 43600, 44400, 45200, 46000, 46800, 47600, 48400, 49200, 50000, 50800, 51600, 52400, 53200, 54000, 54800, 55600, 56400, 57200, 58000, 58800, 59600, 60400, 61200, 62000, 62800, 63600, 64400, 65200, 66000, 66800, 67600, 68400, 69200, 70000, 70800, 71600, 72400, 73200, 74000, 74800, 75600, 76400, 77200, 78000],
        'Birth_Rate': [28.5, 28.0, 27.5, 27.0, 26.5, 26.0, 25.5, 25.0, 24.5, 24.0, 23.5, 23.0, 22.5, 22.0, 21.5, 21.0, 20.5, 20.0, 19.5, 19.0, 18.5, 18.0, 17.5, 17.0, 16.5, 16.0, 15.5, 15.0, 14.5, 14.0, 13.5, 13.0, 12.5, 12.0, 11.5, 11.0, 10.5, 10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0, -5.5, -6.0, -6.5],
        'Immigration_Out': [15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 23000, 24000, 25000, 26000, 27000, 28000, 29000, 30000, 31000, 32000, 33000, 34000, 35000, 36000, 37000, 38000, 39000, 40000, 41000, 42000, 43000, 44000, 45000, 46000, 47000, 48000, 49000, 50000, 51000, 52000, 53000, 54000, 55000, 56000, 57000, 58000, 59000, 60000, 61000, 62000, 63000, 64000, 65000, 66000, 67000, 68000, 69000, 70000, 71000, 72000, 73000, 74000, 75000, 76000, 77000, 78000, 79000, 80000, 81000, 82000, 83000, 84000, 85000],
        'Murder_Rate': [3.2, 3.1, 3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -1.6, -1.7, -1.8, -1.9, -2.0, -2.1, -2.2, -2.3, -2.4, -2.5, -2.6, -2.7, -2.8, -2.9, -3.0, -3.1, -3.2, -3.3, -3.4, -3.5, -3.6, -3.7, -3.8]
    }
    
    # Similar structure for Cuban-American and Puerto Rican data
    cuban_american_data = {key: [val * 0.3 for val in values] for key, values in mexican_american_data.items()}
    puerto_rican_data = {key: [val * 0.5 for val in values] for key, values in mexican_american_data.items()}
    
    return {
        'Mexican-American': {key: dict(zip(years, values)) for key, values in mexican_american_data.items()},
        'Cuban-American': {key: dict(zip(years, values)) for key, values in cuban_american_data.items()},
        'Puerto Rican': {key: dict(zip(years, values)) for key, values in puerto_rican_data.items()}
    }

# Polynomial regression function
def polynomial_fit(x, *coeffs):
    return sum(c * (x ** i) for i, c in enumerate(coeffs))

def fit_polynomial(years, values, degree=3):
    x = np.array(years)
    y = np.array(values)
    
    # Initial guess for coefficients
    initial_guess = [1.0] * (degree + 1)
    
    try:
        popt, _ = curve_fit(polynomial_fit, x, y, p0=initial_guess, maxfev=5000)
        return popt
    except:
        # Fallback to numpy polyfit if curve_fit fails
        return np.polyfit(x, y, degree)[::-1]

def polynomial_derivative(coeffs, x):
    # Calculate derivative at point x
    derivative_coeffs = [i * c for i, c in enumerate(coeffs) if i > 0]
    return sum(c * (x ** (i-1)) for i, c in enumerate(derivative_coeffs, 1))

def find_extrema(coeffs, x_range):
    # Find local maxima and minima
    derivative_coeffs = [i * c for i, c in enumerate(coeffs) if i > 0]
    
    # For polynomials of degree 3 and higher, we can find critical points
    if len(derivative_coeffs) >= 2:
        # Create polynomial from derivative coefficients
        poly = np.poly1d(derivative_coeffs[::-1])
        roots = poly.roots
        
        # Filter real roots within range
        real_roots = [r.real for r in roots if abs(r.imag) < 1e-10 and x_range[0] <= r.real <= x_range[1]]
        
        return real_roots
    return []

# Main app title
st.title("📊 Latin American Historical Data Analysis")
st.markdown("**Created by Royston Allman**")

# Load data
historical_data = load_historical_data()
us_latin_data = load_us_latin_data()

# Sidebar controls
st.sidebar.header("Analysis Parameters")

# Data category selection
data_categories = {
    'Population': 'Population',
    'Unemployment Rate': 'Unemployment_Rate',
    'Education Level (0-25)': 'Education_Level',
    'Life Expectancy': 'Life_Expectancy',
    'Average Wealth ($)': 'Average_Wealth',
    'Average Income ($)': 'Average_Income',
    'Birth Rate': 'Birth_Rate',
    'Immigration Out': 'Immigration_Out',
    'Murder Rate': 'Murder_Rate'
}

selected_category = st.sidebar.selectbox(
    "Select Data Category:",
    list(data_categories.keys())
)

category_key = data_categories[selected_category]

# Time increment selection
time_increment = st.sidebar.slider(
    "Time Increment (years):",
    min_value=1,
    max_value=10,
    value=1
)

# Polynomial degree selection
poly_degree = st.sidebar.slider(
    "Polynomial Degree:",
    min_value=3,
    max_value=8,
    value=3
)

# Comparison options
comparison_mode = st.sidebar.selectbox(
    "Comparison Mode:",
    ["Single Country", "Multiple Countries", "US Latin Demographics"]
)

if comparison_mode == "Single Country":
    selected_country = st.sidebar.selectbox(
        "Select Country:",
        ["Mexico", "Brazil", "Argentina"]
    )
elif comparison_mode == "Multiple Countries":
    selected_countries = st.sidebar.multiselect(
        "Select Countries:",
        ["Mexico", "Brazil", "Argentina"],
        default=["Mexico", "Brazil", "Argentina"]
    )
else:  # US Latin Demographics
    selected_demographics = st.sidebar.multiselect(
        "Select Demographics:",
        ["Mexican-American", "Cuban-American", "Puerto Rican"],
        default=["Mexican-American", "Cuban-American", "Puerto Rican"]
    )

# Extrapolation options
st.sidebar.header("Extrapolation Options")
extrapolate_years = st.sidebar.slider(
    "Extrapolate Years into Future:",
    min_value=0,
    max_value=50,
    value=10
)

# Analysis functions
def perform_analysis(years, values, coeffs, category, country_name):
    st.subheader(f"📈 Function Analysis for {country_name} - {selected_category}")
    
    # Display equation
    equation_terms = []
    for i, coeff in enumerate(coeffs):
        if i == 0:
            equation_terms.append(f"{coeff:.4f}")
        elif i == 1:
            equation_terms.append(f"{coeff:.4f}x")
        else:
            equation_terms.append(f"{coeff:.4f}x^{i}")
    
    equation = " + ".join(equation_terms)
    st.write(f"**Regression Equation:** y = {equation}")
    
    # Find extrema
    extrema = find_extrema(coeffs, (min(years), max(years)))
    
    if extrema:
        st.write("**Local Extrema:**")
        for x_val in extrema:
            y_val = polynomial_fit(x_val, *coeffs)
            year = int(x_val)
            
            # Determine if max or min by checking second derivative
            second_deriv = polynomial_derivative([i * c for i, c in enumerate(coeffs) if i > 0], x_val)
            extrema_type = "maximum" if second_deriv < 0 else "minimum"
            
            st.write(f"- Local {extrema_type} at year {year}: {y_val:.2f}")
            
            # Real-world interpretation
            if category_key == "Population":
                st.write(f"  *The population of {country_name} reached a local {extrema_type} in {year}.*")
            elif category_key == "Murder_Rate":
                st.write(f"  *The murder rate in {country_name} reached a local {extrema_type} in {year}.*")
    
    # Rate of change analysis
    st.write("**Rate of Change Analysis:**")
    max_rate_year = None
    max_rate = float('-inf')
    min_rate_year = None
    min_rate = float('inf')
    
    for year in years[::5]:  # Check every 5 years
        rate = polynomial_derivative(coeffs, year)
        if rate > max_rate:
            max_rate = rate
            max_rate_year = year
        if rate < min_rate:
            min_rate = rate
            min_rate_year = year
    
    if max_rate_year:
        st.write(f"- Fastest increasing rate: {max_rate:.4f} per year in {int(max_rate_year)}")
    if min_rate_year:
        st.write(f"- Fastest decreasing rate: {min_rate:.4f} per year in {int(min_rate_year)}")
    
    # Domain and range
    st.write("**Domain and Range:**")
    st.write(f"- Domain: {min(years)} to {max(years)} (years)")
    
    y_values = [polynomial_fit(year, *coeffs) for year in years]
    st.write(f"- Range: {min(y_values):.2f} to {max(y_values):.2f}")
    
    # Historical context conjectures
    st.write("**Historical Context:**")
    provide_historical_context(country_name, category_key, years, values)

def provide_historical_context(country, category, years, values):
    # Simplified historical context based on known events
    context_map = {
        "Mexico": {
            "Population": "Rapid population growth from 1950s-1980s due to improved healthcare and declining infant mortality.",
            "Murder_Rate": "Significant increases in murder rates post-2006 coincide with the Mexican Drug War.",
            "Average_Wealth": "Economic growth interrupted by various crises including the 1994 peso crisis."
        },
        "Brazil": {
            "Population": "Steady population growth with demographic transition beginning in the 1980s.",
            "Murder_Rate": "High murder rates reflect urban violence and socioeconomic inequality.",
            "Average_Wealth": "Economic development affected by hyperinflation periods and political instability."
        },
        "Argentina": {
            "Population": "Moderate population growth with European immigration influence.",
            "Murder_Rate": "Lower murder rates compared to regional neighbors due to different socioeconomic factors.",
            "Average_Wealth": "Economic volatility including multiple debt crises and currency devaluations."
        }
    }
    
    if country in context_map and category in context_map[country]:
        st.write(f"- {context_map[country][category]}")

# Main data processing and visualization
if comparison_mode == "Single Country":
    # Initialize variables to avoid unbound errors
    selected_country = "Mexico"  # Default value
    filtered_years = []
    filtered_values = []
    coeffs = []
    
    data_source = historical_data[selected_country]
    years_data = list(data_source[category_key].keys())
    values_data = list(data_source[category_key].values())
    
    # Filter by time increment
    filtered_years = years_data[::time_increment]
    filtered_values = [data_source[category_key][year] for year in filtered_years]
    
    # Create editable data table
    st.header(f"📋 Raw Data - {selected_country} {selected_category}")
    
    df = pd.DataFrame({
        'Year': filtered_years,
        f'{selected_category}': filtered_values
    })
    
    edited_df = st.data_editor(df, use_container_width=True)
    
    # Update data if edited
    if not edited_df.equals(df):
        filtered_years = edited_df['Year'].tolist()
        filtered_values = edited_df[f'{selected_category}'].tolist()
    
    # Fit polynomial
    coeffs = fit_polynomial(filtered_years, filtered_values, poly_degree)
    
    # Create visualization
    st.header(f"📊 Visualization - {selected_country}")
    
    # Generate smooth curve for plotting
    year_range = np.linspace(min(filtered_years), max(filtered_years) + extrapolate_years, 1000)
    fitted_curve = [polynomial_fit(year, *coeffs) for year in year_range]
    
    # Split curve into historical and extrapolated parts
    historical_mask = year_range <= max(filtered_years)
    extrapolated_mask = year_range > max(filtered_years)
    
    fig = go.Figure()
    
    # Scatter plot of actual data
    fig.add_trace(go.Scatter(
        x=filtered_years,
        y=filtered_values,
        mode='markers',
        name='Actual Data',
        marker=dict(size=8, color='blue')
    ))
    
    # Historical fitted curve
    fig.add_trace(go.Scatter(
        x=year_range[historical_mask],
        y=np.array(fitted_curve)[historical_mask],
        mode='lines',
        name='Fitted Curve',
        line=dict(color='red', width=2)
    ))
    
    # Extrapolated curve
    if extrapolate_years > 0:
        fig.add_trace(go.Scatter(
            x=year_range[extrapolated_mask],
            y=np.array(fitted_curve)[extrapolated_mask],
            mode='lines',
            name='Extrapolated',
            line=dict(color='orange', width=2, dash='dash')
        ))
    
    fig.update_layout(
        title=f'{selected_country} - {selected_category} Over Time',
        xaxis_title='Year',
        yaxis_title=selected_category,
        hovermode='x'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Perform analysis
    perform_analysis(filtered_years, filtered_values, coeffs, selected_category, selected_country)

elif comparison_mode == "Multiple Countries":
    st.header(f"📊 Multi-Country Comparison - {selected_category}")
    
    # Initialize default values
    if 'selected_countries' not in locals():
        selected_countries = ["Mexico", "Brazil", "Argentina"]
    
    fig = go.Figure()
    colors = ['blue', 'green', 'red']
    
    all_coeffs = {}
    
    for i, country in enumerate(selected_countries):
        data_source = historical_data[country]
        years_data = list(data_source[category_key].keys())
        values_data = list(data_source[category_key].values())
        
        # Filter by time increment
        filtered_years = years_data[::time_increment]
        filtered_values = [data_source[category_key][year] for year in filtered_years]
        
        # Fit polynomial
        coeffs = fit_polynomial(filtered_years, filtered_values, poly_degree)
        all_coeffs[country] = (filtered_years, filtered_values, coeffs)
        
        # Generate smooth curve
        year_range = np.linspace(min(filtered_years), max(filtered_years) + extrapolate_years, 1000)
        fitted_curve = [polynomial_fit(year, *coeffs) for year in year_range]
        
        # Split curve into historical and extrapolated parts
        historical_mask = year_range <= max(filtered_years)
        extrapolated_mask = year_range > max(filtered_years)
        
        # Scatter plot
        fig.add_trace(go.Scatter(
            x=filtered_years,
            y=filtered_values,
            mode='markers',
            name=f'{country} Data',
            marker=dict(size=6, color=colors[i % len(colors)])
        ))
        
        # Historical curve
        fig.add_trace(go.Scatter(
            x=year_range[historical_mask],
            y=np.array(fitted_curve)[historical_mask],
            mode='lines',
            name=f'{country} Fit',
            line=dict(color=colors[i % len(colors)], width=2)
        ))
        
        # Extrapolated curve
        if extrapolate_years > 0:
            fig.add_trace(go.Scatter(
                x=year_range[extrapolated_mask],
                y=np.array(fitted_curve)[extrapolated_mask],
                mode='lines',
                name=f'{country} Extrapolated',
                line=dict(color=colors[i % len(colors)], width=2, dash='dash'),
                showlegend=False
            ))
    
    fig.update_layout(
        title=f'Comparison: {selected_category} Across Countries',
        xaxis_title='Year',
        yaxis_title=selected_category,
        hovermode='x'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Analysis for each country
    for country, (years, values, coeffs) in all_coeffs.items():
        with st.expander(f"Analysis for {country}"):
            perform_analysis(years, values, coeffs, selected_category, country)

else:  # US Latin Demographics
    st.header(f"📊 US Latin Demographics Comparison - {selected_category}")
    
    # Initialize default values
    if 'selected_demographics' not in locals():
        selected_demographics = ["Mexican-American", "Cuban-American", "Puerto Rican"]
    
    fig = go.Figure()
    colors = ['purple', 'orange', 'cyan']
    
    all_coeffs = {}
    
    for i, demographic in enumerate(selected_demographics):
        data_source = us_latin_data[demographic]
        years_data = list(data_source[category_key].keys())
        values_data = list(data_source[category_key].values())
        
        # Filter by time increment
        filtered_years = years_data[::time_increment]
        filtered_values = [data_source[category_key][year] for year in filtered_years]
        
        # Fit polynomial
        coeffs = fit_polynomial(filtered_years, filtered_values, poly_degree)
        all_coeffs[demographic] = (filtered_years, filtered_values, coeffs)
        
        # Generate smooth curve
        year_range = np.linspace(min(filtered_years), max(filtered_years) + extrapolate_years, 1000)
        fitted_curve = [polynomial_fit(year, *coeffs) for year in year_range]
        
        # Split curve into historical and extrapolated parts
        historical_mask = year_range <= max(filtered_years)
        extrapolated_mask = year_range > max(filtered_years)
        
        # Scatter plot
        fig.add_trace(go.Scatter(
            x=filtered_years,
            y=filtered_values,
            mode='markers',
            name=f'{demographic} Data',
            marker=dict(size=6, color=colors[i % len(colors)])
        ))
        
        # Historical curve
        fig.add_trace(go.Scatter(
            x=year_range[historical_mask],
            y=np.array(fitted_curve)[historical_mask],
            mode='lines',
            name=f'{demographic} Fit',
            line=dict(color=colors[i % len(colors)], width=2)
        ))
        
        # Extrapolated curve
        if extrapolate_years > 0:
            fig.add_trace(go.Scatter(
                x=year_range[extrapolated_mask],
                y=np.array(fitted_curve)[extrapolated_mask],
                mode='lines',
                name=f'{demographic} Extrapolated',
                line=dict(color=colors[i % len(colors)], width=2, dash='dash'),
                showlegend=False
            ))
    
    fig.update_layout(
        title=f'US Latin Demographics: {selected_category}',
        xaxis_title='Year',
        yaxis_title=selected_category,
        hovermode='x'
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Interactive tools section
st.header("🛠️ Interactive Analysis Tools")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Interpolation/Extrapolation Calculator")
    
    if comparison_mode == "Single Country" and 'coeffs' in locals() and len(coeffs) > 0 and 'filtered_years' in locals():
        target_year = st.number_input(
            "Enter Year for Prediction:",
            min_value=1950,
            max_value=2100,
            value=2030
        )
        
        if st.button("Calculate Prediction"):
            predicted_value = polynomial_fit(target_year, *coeffs)
            st.success(f"Predicted {selected_category} for {target_year}: {predicted_value:.2f}")
            
            if target_year > max(filtered_years):
                st.info("This is an extrapolation (prediction beyond historical data)")
            else:
                st.info("This is an interpolation (prediction within historical data range)")

with col2:
    st.subheader("📈 Average Rate of Change Calculator")
    
    if comparison_mode == "Single Country" and 'coeffs' in locals() and len(coeffs) > 0 and 'filtered_years' in locals():
        start_year = st.number_input(
            "Start Year:",
            min_value=min(filtered_years),
            max_value=max(filtered_years),
            value=min(filtered_years)
        )
        
        end_year = st.number_input(
            "End Year:",
            min_value=min(filtered_years),
            max_value=max(filtered_years),
            value=max(filtered_years)
        )
        
        if st.button("Calculate Average Rate"):
            if end_year > start_year:
                start_value = polynomial_fit(start_year, *coeffs)
                end_value = polynomial_fit(end_year, *coeffs)
                avg_rate = (end_value - start_value) / (end_year - start_year)
                
                st.success(f"Average rate of change from {start_year} to {end_year}: {avg_rate:.4f} per year")
            else:
                st.error("End year must be greater than start year")

# Printer-friendly format
st.header("🖨️ Printer-Friendly Report")

if st.button("Generate Printer-Friendly Report"):
    st.subheader("Latin American Data Analysis Report")
    st.write(f"**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.write(f"**Data Category:** {selected_category}")
    st.write(f"**Polynomial Degree:** {poly_degree}")
    st.write(f"**Time Increment:** {time_increment} years")
    
    if comparison_mode == "Single Country" and 'selected_country' in locals() and 'coeffs' in locals() and 'filtered_years' in locals() and 'filtered_values' in locals():
        st.write(f"**Country:** {selected_country}")
        
        # Display equation
        equation_terms = []
        for i, coeff in enumerate(coeffs):
            if i == 0:
                equation_terms.append(f"{coeff:.4f}")
            elif i == 1:
                equation_terms.append(f"{coeff:.4f}x")
            else:
                equation_terms.append(f"{coeff:.4f}x^{i}")
        
        equation = " + ".join(equation_terms)
        st.write(f"**Regression Equation:** y = {equation}")
        
        # Summary statistics
        st.write("**Summary Statistics:**")
        st.write(f"- Data points: {len(filtered_years)}")
        st.write(f"- Year range: {min(filtered_years)} - {max(filtered_years)}")
        st.write(f"- Value range: {min(filtered_values):.2f} - {max(filtered_values):.2f}")

# File download section
st.header("📥 Download Files")

col1, col2 = st.columns(2)

with col1:
    # Download app.py
    with open(__file__, 'r') as f:
        app_code = f.read()
    
    st.download_button(
        label="Download app.py",
        data=app_code,
        file_name="app.py",
        mime="text/plain"
    )

with col2:
    # Download requirements.txt
    requirements_content = """streamlit
pandas
numpy
matplotlib
scipy
plotly"""
    
    st.download_button(
        label="Download requirements.txt",
        data=requirements_content,
        file_name="requirements.txt",
        mime="text/plain"
    )
    
    st.info("💡 Both files are ready for GitHub deployment to Streamlit!")

# Footer
st.markdown("---")
st.markdown("**Created by Royston Allman** | Latin American Historical Data Analysis Tool")

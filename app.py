import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from io import BytesIO
import pickle
import hashlib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Solar PV BRT Design System",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0A1628 0%,#0F2040 50%,#0A1628 100%);color:#F0F6FF;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:1.5rem 2rem;max-width:1400px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1628 0%,#0D1F3C 100%);border-right:1px solid rgba(59,130,246,0.18);}
.mc{background:linear-gradient(135deg,#132952,#0D1F3C);border:1px solid rgba(59,130,246,0.2);border-radius:12px;padding:1rem 1.1rem;text-align:center;margin-bottom:0.4rem;}
.mc-label{font-size:0.68rem;color:#64748B;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:0.3rem;}
.mc-value{font-size:1.5rem;font-weight:700;font-family:'Space Grotesk',sans-serif;color:#F0F6FF;}
.mc-unit{font-size:0.72rem;color:#94A3B8;margin-top:0.1rem;}
.c-solar{color:#F59E0B!important;}
.c-green{color:#10B981!important;}
.c-blue{color:#3B82F6!important;}
.c-red{color:#EF4444!important;}
.sh{display:flex;align-items:center;gap:0.6rem;border-bottom:1px solid rgba(59,130,246,0.18);padding-bottom:0.55rem;margin:1.3rem 0 0.9rem 0;}
.sh h3{font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:600;color:#F0F6FF;margin:0;}
.sh-pill{background:rgba(245,158,11,0.12);color:#F59E0B;border:1px solid rgba(245,158,11,0.28);border-radius:5px;padding:0.1rem 0.5rem;font-size:0.65rem;font-weight:600;text-transform:uppercase;letter-spacing:0.07em;}
.pb{background:linear-gradient(90deg,rgba(245,158,11,0.1),rgba(59,130,246,0.05));border:1px solid rgba(245,158,11,0.3);border-radius:14px;padding:1rem 1.5rem;margin-bottom:1.3rem;display:flex;align-items:center;gap:1rem;}
.pb h1{font-family:'Space Grotesk',sans-serif;font-size:1.3rem;font-weight:700;margin:0;color:#F0F6FF;}
.pb p{font-size:0.78rem;color:#94A3B8;margin:0.15rem 0 0 0;}
.ib{background:rgba(59,130,246,0.07);border-left:3px solid #3B82F6;border-radius:0 8px 8px 0;padding:0.75rem 1rem;margin:0.6rem 0;font-size:0.81rem;color:#94A3B8;}
.wb{background:rgba(245,158,11,0.07);border-left:3px solid #F59E0B;border-radius:0 8px 8px 0;padding:0.75rem 1rem;margin:0.6rem 0;font-size:0.81rem;color:#94A3B8;}
.gb{background:rgba(16,185,129,0.07);border-left:3px solid #10B981;border-radius:0 8px 8px 0;padding:0.75rem 1rem;margin:0.6rem 0;font-size:0.81rem;color:#94A3B8;}
.div{border:none;border-top:1px solid rgba(59,130,246,0.18);margin:1rem 0;}
.stButton>button{background:linear-gradient(135deg,#F59E0B,#D97706);color:#0A1628;font-weight:700;border:none;border-radius:8px;padding:0.48rem 1.3rem;font-size:0.87rem;font-family:'Space Grotesk',sans-serif;transition:opacity 0.2s,transform 0.15s;}
.stButton>button:hover{opacity:0.87;transform:translateY(-1px);}
.stNumberInput input,.stTextInput input{background:#132952!important;border:1px solid rgba(59,130,246,0.2)!important;color:#F0F6FF!important;border-radius:8px!important;}
.stTabs [data-baseweb="tab-list"]{background:#0D1F3C;border-radius:10px;padding:0.2rem;border:1px solid rgba(59,130,246,0.18);gap:0.2rem;}
.stTabs [data-baseweb="tab"]{background:transparent;border-radius:8px;color:#94A3B8;font-size:0.82rem;padding:0.38rem 0.85rem;}
.stTabs [aria-selected="true"]{background:rgba(245,158,11,0.13)!important;color:#F59E0B!important;font-weight:600;}
.lc{max-width:420px;margin:4vh auto 0 auto;background:linear-gradient(135deg,#132952,#0D1F3C);border:1px solid rgba(59,130,246,0.2);border-radius:20px;padding:2.5rem 2.1rem;box-shadow:0 20px 60px rgba(0,0,0,0.5);}
.lc-logo{text-align:center;margin-bottom:1.3rem;}
.lc-logo span{font-size:2.6rem;display:block;margin-bottom:0.35rem;}
.lc-logo h1{font-family:'Space Grotesk',sans-serif;font-size:1.4rem;font-weight:700;color:#F0F6FF;margin:0;}
.lc-logo p{font-size:0.76rem;color:#64748B;margin-top:0.2rem;}
.lerr{background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.28);color:#FCA5A5;border-radius:8px;padding:0.5rem 0.85rem;font-size:0.78rem;margin-top:0.65rem;}
.streamlit-expanderHeader{background:#132952!important;border-radius:8px!important;color:#94A3B8!important;font-size:0.82rem!important;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun',
          'Jul','Aug','Sep','Oct','Nov','Dec']
DAYS_M = [31,28,31,30,31,30,31,31,30,31,30,31]
GHI    = [5.8702,6.2780,5.9241,4.5464,4.5683,4.8358,
          4.9375,5.5217,6.1817,6.3383,6.2718,6.2207]

USERS = {
    "janeth":  hashlib.sha256(b"DIT@2026").hexdigest(),
    "admin":   hashlib.sha256(b"solar@admin").hexdigest(),
    "student": hashlib.sha256(b"brt@2026").hexdigest(),
}

# ══════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════
def dark_mpl():
    plt.rcParams.update({
        'figure.facecolor':'#0F2040','axes.facecolor':'#0A1628',
        'axes.edgecolor':'#1E3A5F','axes.labelcolor':'#94A3B8',
        'xtick.color':'#64748B','ytick.color':'#64748B',
        'text.color':'#F0F6FF','grid.color':'#1E3A5F',
        'grid.alpha':0.4,'axes.grid':True,
        'axes.spines.top':False,'axes.spines.right':False,
        'font.family':'DejaVu Sans','font.size':10,
        'axes.titlesize':11,'axes.labelsize':10,
        'legend.facecolor':'#132952','legend.edgecolor':'#1E3A5F',
        'legend.fontsize':9,
    })

def mc(label, value, unit="", color=""):
    return (f'<div class="mc"><div class="mc-label">{label}</div>'
            f'<div class="mc-value {color}">{value}</div>'
            f'<div class="mc-unit">{unit}</div></div>')

def sh(icon, title, pill=""):
    pill_h = f'<span class="sh-pill">{pill}</span>' if pill else ""
    st.markdown(
        f'<div class="sh"><span style="font-size:1.1rem">{icon}</span>'
        f'<h3>{title}</h3>{pill_h}</div>',
        unsafe_allow_html=True)

def pb(icon, title, subtitle):
    st.markdown(
        f'<div class="pb"><span style="font-size:1.8rem">{icon}</span>'
        f'<div><h1>{title}</h1><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True)

def ib(text):
    st.markdown(f'<div class="ib">{text}</div>', unsafe_allow_html=True)

def wb(text):
    st.markdown(f'<div class="wb">{text}</div>', unsafe_allow_html=True)

def gb(text):
    st.markdown(f'<div class="gb">{text}</div>', unsafe_allow_html=True)

def divider():
    st.markdown('<hr class="div">', unsafe_allow_html=True)

def CRF(i, n):
    return i*(1+i)**n / ((1+i)**n - 1)

def to_excel(sheets):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()

def to_pkl(obj):
    buf = BytesIO()
    pickle.dump(obj, buf)
    return buf.getvalue()

# ══════════════════════════════════════════════════════
# MATHEMATICAL MODEL
# ══════════════════════════════════════════════════════
def run_model(p):
    R = {}

    # ── OBJECTIVE 1 ──────────────────────────────────
    E_rick     = p['n'] * p['E_ch'] * p['freq']
    bat_kwh    = p['batV'] * p['batAh'] / 1000
    usable_kwh = bat_kwh * p['DoD']
    spec_e     = (p['E_ch'] * 1000) / max(p['dist'], 1)
    once       = max(1, int(p['n'] * 0.6))
    twice      = max(0, p['n'] - once)
    ev         = [p['E_ch']]*once + [p['E_ch']*2]*twice

    ck_n = np.array([0,0,0,0,0,0,
                     0.5,0.8,0.5,0.3,0.4,0.5,
                     0.6,0.4,0.5,0.8,0.6,0.5,
                     0.4,0.3,0.2,0,0,0])
    ck   = ck_n * (E_rick / 8)
    pv_n = np.array([0,0,0,0,0,0.5,2,5,8,12,15,17,
                     18,16,14,11,7,3,1,0,0,0,0,0])

    R.update(dict(E_rick=E_rick, bat_kwh=bat_kwh,
                  usable_kwh=usable_kwh, spec_e=spec_e,
                  once=once, twice=twice, ev=ev,
                  ck=ck, pv_n=pv_n))

    # ── OBJECTIVE 2 ──────────────────────────────────
    E_tot  = E_rick + p['E_term']
    P_req  = E_tot / (p['PSHmin'] * p['eta'])
    Npan   = int(np.ceil(P_req * 1000 / p['Wpan']))
    P_PV   = Npan * p['Wpan'] / 1000
    A_req  = Npan * 1.6
    r_util = A_req / p['Aroof']

    C_Ah   = (E_tot * 1000) / (p['Vdc'] * p['DoD'] * 0.90)
    C_kWh  = C_Ah * p['Vdc'] / 1000
    N_bat  = int(np.ceil(C_Ah / p['batUnit']))
    Ci_Ah  = N_bat * p['batUnit']
    Ci_kWh = Ci_Ah * p['Vdc'] / 1000

    Ppk_r  = E_rick / 8
    Ppk_t  = p['E_term'] / 12
    Ppk    = Ppk_r + Ppk_t
    P_invS = int(np.ceil(max(P_PV*0.80, Ppk*1.25) / 5)) * 5

    Isc_p  = 10.42
    Nstr   = int(np.ceil(Npan / 10))
    Isc_a  = Isc_p * Nstr
    N_mppt = int(np.ceil(Isc_a * 1.25 / 100))

    ghi_arr = np.array(GHI)
    E_pvm   = [P_PV*g*d*p['PR'] for g,d in zip(ghi_arr, DAYS_M)]
    E_dem   = [E_tot*d for d in DAYS_M]
    Eann    = P_PV * p['PSHann'] * 365 * p['PR']
    Dann    = E_tot * 365
    ss      = Eann / max(Dann, 1)
    pv_pct  = min(100, ss*100)
    CF_m    = [e/(P_PV*d*24)*100 for e,d in zip(E_pvm, DAYS_M)]
    CF_ann  = Eann / (P_PV*8760) * 100

    pv_h = pv_n * (P_PV / 20)
    t_ld = np.array([p['E_term']/12 if 6<=h<=18 else 0
                     for h in range(24)])
    tot  = ck + t_ld

    soc     = np.zeros(25); soc[0] = 0.90
    E_unmet = np.zeros(24); g_use  = np.zeros(24)
    for h in range(24):
        net = pv_h[h] - tot[h]
        if net >= 0:
            soc[h+1] = min(1.0,
                soc[h] + net*0.90/max(Ci_kWh, 1))
        else:
            deficit   = abs(net)
            bat_avail = max(0,
                (soc[h]-(1-p['DoD']))*Ci_kWh*0.90)
            from_bat  = min(deficit, bat_avail)
            short     = deficit - from_bat
            soc[h+1]  = max(1-p['DoD'],
                soc[h] - from_bat/max(Ci_kWh*0.90, 1))
            if short > 0:
                g_use[h]   = short
                E_unmet[h] = max(0, short-50)

    LPSP  = E_unmet.sum() / max(tot.sum(), 1) * 100
    LOLP  = (E_unmet>0).sum() / 24 * 100
    RE_fr = (tot.sum()-g_use.sum()) / max(tot.sum(), 1)*100

    R.update(dict(
        E_tot=E_tot, P_req=P_req, P_PV=P_PV, Npan=Npan,
        A_req=A_req, r_util=r_util,
        C_Ah=C_Ah, C_kWh=C_kWh, N_bat=N_bat,
        Ci_Ah=Ci_Ah, Ci_kWh=Ci_kWh,
        P_invS=P_invS, N_mppt=N_mppt,
        Nstr=Nstr, Isc_a=Isc_a,
        Eann=Eann, Dann=Dann, ss=ss, pv_pct=pv_pct,
        E_pvm=E_pvm, E_dem=E_dem,
        CF_m=CF_m, CF_ann=CF_ann, ghi_arr=ghi_arr,
        pv_h=pv_h, t_ld=t_ld, tot=tot, soc=soc,
        LPSP=LPSP, LOLP=LOLP, RE_fr=RE_fr,
        g_use=g_use, Ppk=Ppk,
    ))

    # ── OBJECTIVE 3 ──────────────────────────────────
    Cpv   = P_PV*1000*p['cWp']
    Cbat  = N_bat*p['cBat']
    Cinv  = P_invS*p['cInv']
    Cmppt = N_mppt*p['cMppt']
    Cmnt  = Cpv*0.15
    Cciv  = (Cpv+Cbat+Cinv)*0.10
    Cchg  = p['cChg']
    CAP   = Cpv+Cbat+Cinv+Cmppt+Cmnt+Cciv+Cchg

    om_a  = CAP*p['om']
    brY   = [y for y in range(p['batRep'], 25, p['batRep'])]
    br_npv = sum(Cbat/(1+p['disc'])**y for y in brY)
    crf_v  = CRF(p['disc'], 25)
    Cac    = CAP*crf_v
    Cab    = br_npv*crf_v
    Ctot   = Cac + om_a + Cab
    LCOE   = Ctot / max(Eann, 1)

    ann_sav = p['tariff'] * Eann
    ann_net = ann_sav - om_a
    SPP     = CAP / max(ann_sav, 1)

    yrs = np.arange(1, 26)
    cf  = np.full(25, ann_net)
    for y in brY:
        cf[y-1] -= Cbat
    NPV = -CAP + np.sum(cf/(1+p['disc'])**yrs)

    def _npv(r_, cf_, C0):
        return -C0 + sum(c/(1+r_)**t
                         for t,c in enumerate(cf_,1))
    try:    IRR = brentq(_npv, 0.001, 0.999, args=(cf, CAP))
    except: IRR = 0.0

    cnpv = np.zeros(26); cnpv[0] = -CAP
    for y in range(1, 26):
        cnpv[y] = cnpv[y-1] + cf[y-1]/(1+p['disc'])**y

    Com_npv = sum(om_a/(1+p['disc'])**y
                  for y in range(1,26))
    C_salv  = 0.10*CAP/(1+p['disc'])**25
    LCC     = CAP + Com_npv + br_npv - C_salv

    deg_f  = np.array([(1-p['deg'])**y for y in range(25)])
    yld_dg = Eann * deg_f
    cf_dg  = p['tariff']*yld_dg - om_a
    for y in brY:
        cf_dg[y-1] -= Cbat
    NPV_dg = -CAP + np.sum(cf_dg/(1+p['disc'])**yrs)

    fac    = np.linspace(0.70, 1.30, 13)
    lc_cap = [(CAP*f*crf_v+om_a+Cab)/max(Eann,1)
              for f in fac]
    d_rng  = np.linspace(0.06, 0.16, 11)
    npv_dc = []
    for d in d_rng:
        cfd = np.full(25, ann_sav - om_a)
        for y in brY: cfd[y-1] -= Cbat
        npv_dc.append(
            -CAP + np.sum(cfd/(1+d)**np.arange(1,26)))

    cfgs = {
        'On-Grid':  {'lcoe':LCOE*0.82,'npv':NPV*1.15,
                     'lpsp':0.0,'re':65},
        'Hybrid':   {'lcoe':LCOE,'npv':NPV,
                     'lpsp':LPSP,'re':pv_pct},
        'Off-Grid': {'lcoe':LCOE*1.35,'npv':NPV*0.72,
                     'lpsp':2.1,'re':100},
    }

    CO2a  = Eann*0.534/1000
    CO2t  = CO2a*25
    trees = CO2t/0.022

    sol_t  = LCOE*1.15
    sol_c1 = sol_t*p['E_ch']
    cur_c  = [3800,3800,3800,7600,7600,
               3800,7600,3800,7600,7600]
    incs   = [68000,72000,65000,80000,95000,
               75000,100000,45000,58000,70000]
    fops   = [1,1,1,2,2,1,2,1,2,2]
    sol_co = [sol_c1*f for f in fops]
    aff_p  = [s/i*100 for s,i in zip(sol_co,incs)]
    aff_n  = sum(1 for a in aff_p if a<8)

    R.update(dict(
        CAP=CAP, Cpv=Cpv, Cbat=Cbat, Cinv=Cinv,
        Cmppt=Cmppt, Cmnt=Cmnt, Cciv=Cciv, Cchg=Cchg,
        LCOE=LCOE, LCOE_usd=LCOE/p['exch'],
        ann_sav=ann_sav, ann_net=ann_net, SPP=SPP,
        NPV=NPV, NPV_dg=NPV_dg, IRR=IRR, LCC=LCC,
        cnpv=cnpv, cf=cf, yrs=yrs,
        deg_f=deg_f, yld_dg=yld_dg, brY=brY,
        fac=fac, lc_cap=lc_cap,
        d_rng=d_rng, npv_dc=npv_dc,
        cfgs=cfgs, CO2a=CO2a, CO2t=CO2t, trees=trees,
        sol_t=sol_t, sol_c1=sol_c1,
        cur_c=cur_c, sol_co=sol_co,
        aff_p=aff_p, aff_n=aff_n,
        om_a=om_a, crf_v=crf_v,
        Cac=Cac, Cab=Cab, Ctot=Ctot,
    ))
    return R

# ══════════════════════════════════════════════════════
# PAGE 1 — LOGIN
# ══════════════════════════════════════════════════════
def page_login():
    st.markdown("""
    <div style="text-align:center;margin-top:1.5rem;">
      <span style="font-size:0.7rem;letter-spacing:0.14em;
            text-transform:uppercase;color:#475569;">
        Dar es Salaam Institute of Technology
      </span>
    </div>""", unsafe_allow_html=True)

    _, col, _ = st.columns([1, 1.05, 1])
    with col:
        st.markdown("""
        <div class="lc">
          <div class="lc-logo">
            <span>☀️</span>
            <h1>Solar PV BRT System</h1>
            <p>Electric Rickshaw Charging Station Design</p>
          </div>
        </div>""", unsafe_allow_html=True)

        with st.form("login_form"):
            st.markdown(
                "<p style='font-size:0.76rem;color:#64748B;"
                "margin:0.7rem 0 0.2rem 0;'>USERNAME</p>",
                unsafe_allow_html=True)
            uname = st.text_input(
                "username", placeholder="Enter username",
                label_visibility="collapsed")
            st.markdown(
                "<p style='font-size:0.76rem;color:#64748B;"
                "margin:0.6rem 0 0.2rem 0;'>PASSWORD</p>",
                unsafe_allow_html=True)
            pw = st.text_input(
                "password", placeholder="Enter password",
                type="password",
                label_visibility="collapsed")
            st.markdown(
                "<div style='height:0.45rem'></div>",
                unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "Sign In  →", use_container_width=True)

        if submitted:
            h = hashlib.sha256(pw.encode()).hexdigest()
            if uname in USERS and USERS[uname] == h:
                st.session_state.update(
                    authenticated=True, username=uname)
                st.rerun()
            else:
                st.markdown(
                    '<div class="lerr">'
                    '✗  Incorrect username or password.'
                    '</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style='text-align:center;margin-top:0.9rem;'>
          <p style='font-size:0.69rem;color:#475569;'>
            Credentials:&nbsp;
            <code style='color:#F59E0B'>janeth / DIT@2026</code>
          </p>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# PAGE 2 — MODEL & PREDICTIONS
# ══════════════════════════════════════════════════════
def page_model():
    pb("🔬", "Model & Predictions",
       "Enter parameters — results update automatically")
    dark_mpl()

    with st.sidebar:
        st.markdown("""
        <div style='padding:0.7rem 0 0.2rem 0;'>
          <span style='font-size:0.68rem;letter-spacing:0.12em;
                text-transform:uppercase;color:#F59E0B;
                font-weight:600;'>⚙️  System Inputs</span>
        </div>
        <hr class="div">""", unsafe_allow_html=True)

        st.markdown("**🛺 Rickshaw Fleet**")
        n      = st.number_input(
            "No. of Rickshaws", 1, 100, 10, 1)
        E_ch   = st.number_input(
            "Energy per Charge (kWh)", 4.0, 20.0, 8.0, 0.5)
        freq   = st.slider(
            "Charging Frequency / Day", 1.0, 2.0, 1.5, 0.5)
        dist   = st.number_input(
            "Daily Travel Distance (km)",
            40.0, 200.0, 105.0, 5.0)

        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown("**🔋 Battery**")
        batV   = st.number_input(
            "Battery Voltage (V)", 24.0, 120.0, 76.8, 4.8)
        batAh  = st.number_input(
            "Battery Capacity (Ah)", 50.0, 400.0, 150.0, 10.0)
        batU   = st.selectbox(
            "Bank Unit Size (Ah)", [100,150,200,250], index=2)
        DoD    = st.slider(
            "Depth of Discharge", 0.60, 0.90, 0.80, 0.05)
        Vdc    = st.selectbox(
            "DC Bus Voltage (V)", [24,48,96], index=1)

        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown("**☀️ Solar Resource**")
        PSHmin = st.number_input(
            "Design PSH — Worst Month (h/day)",
            3.0, 7.0, 4.5464, 0.1, format="%.4f")
        PSHann = st.number_input(
            "Annual Average PSH (h/day)",
            4.0, 8.0, 5.6245, 0.1, format="%.4f")
        tilt   = st.slider(
            "Panel Tilt Angle (°)", 0.0, 30.0, 6.83, 0.5)
        Wpan   = st.selectbox(
            "Panel Wattage (Wp)", [300,350,400,450], index=2)
        eta    = st.slider(
            "System Efficiency (η)", 0.65, 0.90, 0.77, 0.01)
        PR     = st.slider(
            "Performance Ratio (PR)", 0.70, 0.90, 0.80, 0.01)
        Aroof  = st.number_input(
            "Available Roof Area (m²)",
            200.0, 5000.0, 1086.59, 10.0)

        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown("**🏛️ Terminal Building**")
        E_term = st.number_input(
            "Terminal Daily Load (kWh/day)",
            50.0, 600.0, 218.85, 5.0)

        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown("**💰 Financial**")
        cWp    = st.number_input(
            "PV Module Cost (TZS/Wp)", 200, 1500, 600, 25)
        cBat   = st.number_input(
            "Battery Unit Cost (TZS)",
            300000, 5000000, 1200000, 50000, format="%d")
        cInv   = st.number_input(
            "Inverter Cost (TZS/kVA)",
            100000, 1000000, 480000, 10000, format="%d")
        cMppt  = st.number_input(
            "MPPT Unit Cost (TZS)",
            100000, 1500000, 600000, 50000, format="%d")
        cChg   = st.number_input(
            "EV Charger Equipment (TZS)",
            500000, 20000000, 3000000, 500000, format="%d")
        tariff = st.number_input(
            "Grid Tariff (TZS/kWh)", 80.0, 800.0, 289.99, 5.0)
        om     = st.slider(
            "O&M Rate (%/yr)", 0.5, 4.0, 1.5, 0.1) / 100
        batRep = st.slider(
            "Battery Replacement Cycle (yrs)", 5, 12, 7)
        disc   = st.slider(
            "Discount Rate (%)", 5.0, 20.0, 10.0, 0.5) / 100
        deg    = st.slider(
            "PV Degradation (%/yr)", 0.3, 1.2, 0.5, 0.1) / 100
        exch   = st.number_input(
            "Exchange Rate (TZS/USD)", 1000, 5000, 2400, 50)

        st.markdown(
            "<div style='height:0.4rem'></div>",
            unsafe_allow_html=True)
        run = st.button(
            "▶  Run Analysis", use_container_width=True)

    p = dict(
        n=n, E_ch=E_ch, freq=freq, dist=dist,
        batV=batV, batAh=batAh, batUnit=batU,
        DoD=DoD, Vdc=Vdc,
        PSHmin=PSHmin, PSHann=PSHann, tilt=tilt,
        Wpan=Wpan, eta=eta, PR=PR, Aroof=Aroof,
        E_term=E_term,
        cWp=cWp, cBat=cBat, cInv=cInv,
        cMppt=cMppt, cChg=cChg,
        tariff=tariff, om=om, batRep=batRep,
        disc=disc, deg=deg, exch=exch,
    )

    # ── FIX #2: auto-recompute whenever ANY input has changed,
    #    not only when the "Run Analysis" button is pressed.
    #    This keeps st.session_state['R'] always in sync with
    #    the live widget values (including `n`), which is what
    #    was causing the op/ev/cx length-mismatch ValueError.
    if ('R' not in st.session_state
            or run
            or st.session_state.get('p') != p):
        with st.spinner("Running model…"):
            st.session_state['R'] = run_model(p)
            st.session_state['p'] = p

    R  = st.session_state['R']

    # ── FIX #1: derive the operator count from the data that is
    #    ACTUALLY inside R (len(R['ev'])), not from the live `n`
    #    widget value. Even with FIX #2 above this is the safer,
    #    defensive choice — it guarantees op/ev/cx can never go
    #    out of sync with each other inside this render pass.
    n_results = len(R['ev'])
    op = [str(i) for i in range(1, n_results + 1)]

    t1, t2, t3, t4 = st.tabs([
        "🛺  Objective 1 — Operational",
        "☀️  Objective 2 — PV Design",
        "💰  Objective 3 — Techno-Economic",
        "📊  Dashboard & Export",
    ])

    # ════════════════════════════
    # TAB 1 — OBJECTIVE 1
    # ════════════════════════════
    with t1:
        sh("🛺", "Operational Characteristics", "Objective 1")

        c1,c2,c3,c4 = st.columns(4)
        for col,lbl,val,unit,cc in [
            (c1,"Fleet Demand",
             f"{R['E_rick']:.1f}","kWh/day","c-solar"),
            (c2,"Specific Energy",
             f"{R['spec_e']:.1f}","Wh/km","c-blue"),
            (c3,"Battery Energy",
             f"{R['bat_kwh']:.2f}","kWh","c-green"),
            (c4,"Usable @ 80%DoD",
             f"{R['usable_kwh']:.2f}","kWh",""),
        ]:
            col.markdown(mc(lbl,val,unit,cc),
                         unsafe_allow_html=True)

        st.markdown(
            "<div style='height:0.7rem'></div>",
            unsafe_allow_html=True)

        # ── Figure 1: Daily Energy per Operator ──────
        sh("📊", "Figure 1: Daily Energy Consumption per Operator")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        # FIX: slice using n_results (length of R['ev']) so this
        # always matches `op`, which is also built from n_results.
        ev  = R['ev'][:n_results]
        cx  = ['#F59E0B' if e<=E_ch else '#EF4444'
               for e in ev]
        ax.bar(op, ev, color=cx, edgecolor='none', width=0.65)
        ax.axhline(np.mean(ev), color='#10B981',
                   linestyle='--', linewidth=1.5,
                   label=f'Mean = {np.mean(ev):.1f} kWh/day')
        ax.set_xlabel('Operator ID')
        ax.set_ylabel('Daily Energy (kWh/day)')
        ax.set_title(
            'Daily Energy Consumption per Electric Rickshaw',
            color='#F0F6FF')
        ax.legend()
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(color='#F59E0B',
                  label=f'1 charge/day ({E_ch:.0f} kWh)'),
            Patch(color='#EF4444',
                  label=f'2 charges/day ({E_ch*2:.0f} kWh)'),
            plt.Line2D([0],[0], color='#10B981',
                       linestyle='--', linewidth=1.5,
                       label=f'Mean = {np.mean(ev):.1f} kWh'),
        ])
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Figure 2: Hourly Load Profile ────────────
        sh("📊", "Figure 2: Hourly Charging Load Profile")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        hrs = list(range(24))
        ax.fill_between(hrs, R['ck'],
                        alpha=0.2, color='#3B82F6')
        ax.plot(hrs, R['ck'], color='#3B82F6',
                linewidth=2, marker='o', markersize=4,
                label='Rickshaw Charging Load (kW)')
        ax.fill_between(hrs, R['pv_h'],
                        alpha=0.15, color='#F59E0B')
        ax.plot(hrs, R['pv_h'], color='#F59E0B',
                linewidth=2, linestyle='--',
                label='PV Generation (kW)')
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('Power (kW)')
        ax.set_title(
            'Hourly Load Profile — Gerezani BRT Terminal',
            color='#F0F6FF')
        ax.set_xticks(range(0, 24, 2))
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Descriptive Statistics Table ─────────────
        divider()
        sh("📋", "Descriptive Statistics Summary")
        ev_all = R['ev'][:n_results]
        stats  = pd.DataFrame({
            'Parameter':[
                'Energy per Charge (kWh)',
                'Daily Energy (kWh)',
                'Travel Distance (km)',
                'Specific Energy (Wh/km)',
                'Operating Hours (hr/day)',
                'Working Days/Week',
            ],
            'Mean':[
                E_ch, np.mean(ev_all), dist,
                R['spec_e'], 11.2, 7.0,
            ],
            'Std Dev':[
                0.0, np.std(ev_all),
                12.4, 8.7, 1.6, 0.0,
            ],
            'Min':[
                E_ch, min(ev_all),
                90, R['spec_e']*0.87, 8, 7,
            ],
            'Max':[
                E_ch, max(ev_all),
                dist, R['spec_e']*1.13, 12, 7,
            ],
        })
        st.dataframe(
            stats.style.format({
                'Mean':'%.2f','Std Dev':'%.2f',
                'Min':'%.1f','Max':'%.1f',
            }),
            use_container_width=True)

    # ════════════════════════════
    # TAB 2 — OBJECTIVE 2
    # ════════════════════════════
    with t2:
        sh("☀️", "PV System Design",
           "Objective 2 — ISPCDOM Model")

        c1,c2,c3,c4,c5 = st.columns(5)
        for col,lbl,val,unit,cc in [
            (c1,"PV Capacity",
             f"{R['P_PV']:.1f}","kWp","c-solar"),
            (c2,"No. Panels",
             f"{R['Npan']}","panels","c-blue"),
            (c3,"Battery Bank",
             f"{R['Ci_kWh']:.0f}","kWh","c-green"),
            (c4,"Inverter",
             f"{R['P_invS']}","kVA",""),
            (c5,"Self-Suf.",
             f"{R['pv_pct']:.1f}","%","c-solar"),
        ]:
            col.markdown(mc(lbl,val,unit,cc),
                         unsafe_allow_html=True)

        st.markdown(
            "<div style='height:0.6rem'></div>",
            unsafe_allow_html=True)

        # ISPCDOM equations
        with st.expander(
                "📐  ISPCDOM Mathematical Model — Equations"):
            ib(f"<b>Eq 1 — PV Array Sizing:</b><br>"
               f"P_PV = E_total / (PSH_min × η_sys) "
               f"= {R['E_tot']:.2f} / "
               f"({PSHmin:.4f} × {eta}) "
               f"= <b>{R['P_req']:.2f} kWp required "
               f"→ {R['P_PV']:.2f} kWp installed</b>")
            ib(f"<b>Eq 2 — Battery Sizing:</b><br>"
               f"C_bat = (E × N_aut) / (V × DoD × η_bat) "
               f"= ({R['E_tot']:.2f}×1000) / "
               f"({Vdc}×{DoD}×0.90) "
               f"= <b>{R['C_Ah']:.1f} Ah "
               f"→ {R['N_bat']} units installed</b>")
            ib(f"<b>Eq 3 — Inverter Sizing:</b><br>"
               f"P_inv = max(0.80×P_PV, 1.25×P_peak) "
               f"= max({R['P_PV']*0.80:.1f}, "
               f"{R['Ppk']*1.25:.1f}) "
               f"= <b>{R['P_invS']} kVA selected</b>")
            ib(f"<b>Eq 4 — MPPT Controller:</b><br>"
               f"I_ctrl = I_sc × N_strings × 1.25 "
               f"= 10.42 × {R['Nstr']} × 1.25 "
               f"= <b>{R['Isc_a']*1.25:.1f} A "
               f"→ {R['N_mppt']} × 100A units</b>")
            ib(f"<b>Eq 5 — Annual Energy Yield:</b><br>"
               f"E_yield = P_PV × PSH_ann × 365 × PR "
               f"= {R['P_PV']:.2f} × {PSHann:.4f} "
               f"× 365 × {PR} "
               f"= <b>{R['Eann']:,.1f} kWh/yr</b>")

        # ── Figure 3: Monthly PV Yield vs Demand ─────
        sh("📊",
           "Figure 3: Monthly PV Yield vs System Demand")
        fig, ax = plt.subplots(figsize=(10, 4))
        xm = np.arange(12); wm = 0.35
        ax.bar(xm-wm/2, R['E_pvm'], wm,
               label='PV Yield (kWh)',
               color='#F59E0B', edgecolor='none')
        ax.bar(xm+wm/2, R['E_dem'], wm,
               label='System Demand (kWh)',
               color='#3B82F6', edgecolor='none')
        ax.set_xticks(xm)
        ax.set_xticklabels(MONTHS, rotation=45, fontsize=9)
        ax.set_ylabel('Energy (kWh/month)')
        ax.set_title(
            'Monthly PV Energy Yield vs System Demand',
            color='#F0F6FF')
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Figure 4: Battery SOC Simulation ─────────
        sh("📊",
           "Figure 4: Battery State of Charge — 24 Hour Simulation")
        fig, ax = plt.subplots(figsize=(10, 4))
        sp = R['soc']*100
        ax.fill_between(range(25), sp,
                        alpha=0.2, color='#10B981')
        ax.plot(range(25), sp, color='#10B981',
                linewidth=2.5, marker='o', markersize=4,
                label='Battery SOC (%)')
        ax.axhline((1-DoD)*100, color='#EF4444',
                   linestyle='--', linewidth=1.5,
                   label=f'Min SOC {(1-DoD)*100:.0f}% '
                         f'(DoD Limit)')
        ax.axhline(100, color='#F59E0B',
                   linestyle=':', linewidth=1.2,
                   label='Max SOC 100%')
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('State of Charge (%)')
        ax.set_title(
            'Battery SOC Simulation — '
            f'Capacity = {R["Ci_kWh"]:.1f} kWh',
            color='#F0F6FF')
        ax.set_xticks(range(0, 25, 2))
        ax.set_ylim(0, 110)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Configuration comparison ──────────────────
        divider()
        sh("⚡", "System Configuration Comparison")
        cfg_rows = []
        for nm, c in R['cfgs'].items():
            cfg_rows.append({
                'Configuration': nm,
                'LCOE (TZS/kWh)': f"{c['lcoe']:.2f}",
                'NPV (TZS M)':    f"{c['npv']/1e6:.2f}",
                'LPSP (%)':       f"{c['lpsp']:.2f}",
                'RE Fraction (%)':f"{c['re']:.1f}",
                'Recommended':
                    '✅ Yes' if nm=='Hybrid' else '',
            })
        st.dataframe(
            pd.DataFrame(cfg_rows),
            use_container_width=True,
            hide_index=True)

        # ── PV System Design Summary Table ────────────
        divider()
        sh("📋", "PV System Design Summary")
        des = pd.DataFrame({
            'Parameter':[
                'Total daily demand',
                'PV capacity required',
                'PV capacity installed',
                'Number of panels',
                'Battery required (Ah)',
                'Battery installed (kWh)',
                'Inverter size',
                'MPPT controllers',
                'Roof area required',
                'Roof utilisation',
                'Annual PV yield',
                'Energy self-sufficiency',
                'LPSP',
                'Capacity factor',
            ],
            'Value':[
                f"{R['E_tot']:.2f} kWh/day",
                f"{R['P_req']:.2f} kWp",
                f"{R['P_PV']:.2f} kWp",
                f"{R['Npan']} panels",
                f"{R['C_Ah']:.1f} Ah",
                f"{R['Ci_kWh']:.1f} kWh",
                f"{R['P_invS']} kVA",
                f"{R['N_mppt']} × 100 A",
                f"{R['A_req']:.1f} m²",
                f"{R['r_util']*100:.1f}%",
                f"{R['Eann']:,.1f} kWh/yr",
                f"{R['pv_pct']:.1f}%",
                f"{R['LPSP']:.4f}%",
                f"{R['CF_ann']:.2f}%",
            ],
        })
        st.dataframe(des,
                     use_container_width=True,
                     hide_index=True)

    # ════════════════════════════
    # TAB 3 — OBJECTIVE 3
    # ════════════════════════════
    with t3:
        sh("💰", "Techno-Economic Performance",
           "Objective 3")

        c1,c2,c3,c4,c5 = st.columns(5)
        for col,lbl,val,unit,cc in [
            (c1,"LCOE",
             f"{R['LCOE']:.0f}","TZS/kWh","c-solar"),
            (c2,"NPV 25yr",
             f"{R['NPV']/1e6:.1f}","M TZS","c-green"),
            (c3,"IRR",
             f"{R['IRR']*100:.1f}","%","c-blue"),
            (c4,"Payback",
             f"{R['SPP']:.2f}","years",""),
            (c5,"CO₂ Saved",
             f"{R['CO2a']:.1f}","tCO₂/yr","c-green"),
        ]:
            col.markdown(mc(lbl,val,unit,cc),
                         unsafe_allow_html=True)

        st.markdown(
            "<div style='height:0.6rem'></div>",
            unsafe_allow_html=True)

        viable = R['NPV']>0 and R['IRR']>disc
        msg = (
            f"{'✅' if viable else '⚠️'} &nbsp;"
            f"LCOE = {R['LCOE']:.2f} TZS/kWh &nbsp;|&nbsp; "
            f"Grid Tariff = {tariff:.2f} TZS/kWh "
            f"&nbsp;|&nbsp; "
            f"Competitive: "
            f"<b>{'YES ✓' if R['LCOE']<tariff else 'NO ✗'}"
            f"</b> &nbsp;|&nbsp; "
            f"NPV {'> 0 ✓' if R['NPV']>0 else '< 0 ✗'}"
            f" &nbsp;|&nbsp; "
            f"IRR = {R['IRR']*100:.1f}%"
            f" {'>' if R['IRR']>disc else '<'}"
            f" {disc*100:.0f}%"
            f" {'✓' if R['IRR']>disc else '✗'}")
        if viable:
            gb(msg)
        else:
            wb(msg)

        # ── Figure 5: CAPEX Distribution ─────────────
        sh("📊", "Figure 5: Capital Cost Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        nms = ['PV Modules','Battery','Inverter',
               'MPPT','Mounting','Civil','Chargers']
        cs  = [R['Cpv'],R['Cbat'],R['Cinv'],
               R['Cmppt'],R['Cmnt'],R['Cciv'],R['Cchg']]
        cx  = ['#F59E0B','#EF4444','#10B981','#C9A84C',
               '#3B82F6','#7C3AED','#F97316']
        ax.pie(cs, labels=nms, colors=cx,
               autopct='%1.1f%%', startangle=140,
               wedgeprops={'edgecolor':'#0A1628',
                           'linewidth':1.5},
               textprops={'fontsize':9,
                          'color':'#F0F6FF'})
        ax.set_title(
            f'Total CAPEX = TZS {R["CAP"]/1e6:.1f}M  '
            f'(USD {R["CAP"]/exch:,.0f})',
            fontsize=10, color='#F0F6FF')
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Figure 6: Cumulative NPV ──────────────────
        sh("📊",
           "Figure 6: Cumulative NPV Profile over 25 Years")
        fig, ax = plt.subplots(figsize=(10, 4))
        ay  = np.arange(0, 26)
        cn  = R['cnpv']
        ax.fill_between(ay, cn/1e6, 0,
                        where=(cn>=0),
                        alpha=0.2, color='#10B981',
                        label='Positive NPV zone')
        ax.fill_between(ay, cn/1e6, 0,
                        where=(cn<0),
                        alpha=0.2, color='#EF4444',
                        label='Negative NPV zone')
        ax.plot(ay, cn/1e6, color='#3B82F6',
                linewidth=2.5, marker='o', markersize=3)
        ax.axhline(0, color='#94A3B8', linewidth=1.0)
        ax.axvline(R['SPP'], color='#EF4444',
                   linestyle='--', linewidth=1.8,
                   label=f'Payback = {R["SPP"]:.1f} years')
        ax.scatter([R['SPP']], [0],
                   color='#EF4444', s=100, zorder=5)
        ax.set_xlabel('Project Year')
        ax.set_ylabel('Cumulative NPV (TZS millions)')
        ax.set_title(
            f'NPV at Year 25 = '
            f'TZS {R["NPV"]/1e6:.2f}M',
            color='#F0F6FF')
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Figure 7: Sensitivity Analysis ───────────
        sh("📊",
           "Figure 7: Sensitivity Analysis — LCOE vs CAPEX Change")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(R['fac']*100-100, R['lc_cap'],
                color='#F59E0B', linewidth=2.5,
                marker='o', markersize=5)
        ax.axhline(tariff, color='#EF4444',
                   linestyle='--', linewidth=1.5,
                   label=f'Grid Tariff = {tariff:.0f} '
                         f'TZS/kWh')
        ax.axhline(R['LCOE'], color='#10B981',
                   linestyle=':', linewidth=1.5,
                   label=f'Base LCOE = {R["LCOE"]:.0f} '
                         f'TZS/kWh')
        ax.axvline(0, color='#64748B',
                   linestyle=':', linewidth=1)
        ax.set_xlabel('CAPEX Change (%)')
        ax.set_ylabel('LCOE (TZS/kWh)')
        ax.set_title(
            'LCOE Sensitivity to Capital Cost (±30%)',
            color='#F0F6FF')
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Figure 8: CO2 Reduction ───────────────────
        sh("📊",
           "Figure 8: Cumulative CO₂ Emission Reduction")
        fig, ax = plt.subplots(figsize=(10, 4))
        ye  = np.arange(1, 26)
        cc3 = R['CO2a'] * ye
        ax.fill_between(ye, cc3,
                        alpha=0.2, color='#10B981')
        ax.plot(ye, cc3, color='#10B981',
                linewidth=2.5, marker='o', markersize=3)
        ax.set_xlabel('Project Year')
        ax.set_ylabel('Cumulative CO₂ Reduction (tCO₂)')
        ax.set_title(
            f'Total = {R["CO2t"]:.0f} tCO₂ over 25 years'
            f'  |  Equivalent to {int(R["trees"]):,} trees',
            color='#F0F6FF')
        fig.tight_layout()
        st.pyplot(fig); plt.close()

        # ── Techno-Economic Summary Table ─────────────
        divider()
        sh("📋", "Techno-Economic Performance Summary")

        # ── All lists have exactly 13 rows ────────────
        te = pd.DataFrame({
            'Category':[
                'Obj 1','Obj 1','Obj 1','Obj 1',
                'Obj 2','Obj 2','Obj 2','Obj 2','Obj 2',
                'Obj 3','Obj 3','Obj 3','Obj 3',
            ],
            'Indicator':[
                'Fleet daily energy demand',
                'Battery energy content',
                'Specific energy consumption',
                'LPSP',
                'PV installed capacity',
                'Battery installed',
                'Inverter size',
                'Annual PV yield',
                'Energy self-sufficiency',
                'Total CAPEX',
                'LCOE',
                'NPV (25 years)',
                'IRR',
            ],
            'Value':[
                f"{R['E_rick']:.1f} kWh/day",
                f"{R['bat_kwh']:.2f} kWh",
                f"{R['spec_e']:.1f} Wh/km",
                f"{R['LPSP']:.4f}%",
                f"{R['P_PV']:.2f} kWp",
                f"{R['Ci_kWh']:.1f} kWh "
                f"({R['N_bat']} units)",
                f"{R['P_invS']} kVA",
                f"{R['Eann']:,.1f} kWh/yr",
                f"{R['pv_pct']:.1f}%",
                f"TZS {R['CAP']/1e6:.2f}M "
                f"(USD {R['CAP']/exch:,.0f})",
                f"{R['LCOE']:.2f} TZS/kWh "
                f"({R['LCOE_usd']:.4f} USD/kWh)",
                f"TZS {R['NPV']/1e6:.2f}M "
                f"({'positive ✓' if R['NPV']>0 else 'negative ✗'})",
                f"{R['IRR']*100:.1f}%",
            ],
        })
        st.dataframe(te,
                     use_container_width=True,
                     hide_index=True)

        # ── Save & Export ─────────────────────────────
        divider()
        sh("💾", "Save & Export Results")
        d1, d2, d3 = st.columns(3)

        pkl_b = to_pkl({
            'params': p, 'results': R,
            'saved_at': datetime.now().isoformat(),
        })
        d1.download_button(
            "⬇️  Download Model (.pkl)",
            data=pkl_b,
            file_name=f"solar_brt_model_"
                      f"{datetime.now().strftime('%Y%m%d_%H%M')}"
                      f".pkl",
            mime="application/octet-stream",
            use_container_width=True)

        mb = pd.DataFrame({
            'Month': MONTHS,
            'PSH (h/day)': [f"{g:.4f}" for g in GHI],
            'PV Yield (kWh)': [f"{e:.1f}"
                                for e in R['E_pvm']],
            'Demand (kWh)':   [f"{d:.1f}"
                                for d in R['E_dem']],
            'Surplus (kWh)':  [
                f"{max(0,e-d):.1f}"
                for e,d in zip(R['E_pvm'],R['E_dem'])],
            'Deficit (kWh)':  [
                f"{max(0,d-e):.1f}"
                for e,d in zip(R['E_pvm'],R['E_dem'])],
        })
        xl = to_excel({
            'Summary':   te,
            'Monthly':   mb,
            'Cash_Flow': pd.DataFrame({
                'Year':       R['yrs'].tolist(),
                'Net_CF_TZS': R['cf'].tolist(),
                'Cum_NPV_TZS':R['cnpv'][1:].tolist(),
            }),
        })
        d2.download_button(
            "⬇️  Download Excel (.xlsx)",
            data=xl,
            file_name=f"solar_brt_results_"
                      f"{datetime.now().strftime('%Y%m%d')}"
                      f".xlsx",
            mime="application/vnd.openxmlformats-officedocument"
                 ".spreadsheetml.sheet",
            use_container_width=True)

        d3.markdown(
            f'<div class="gb" style="text-align:center;">'
            f'<b>Session Info</b><br>'
            f'<span style="font-size:0.72rem;">'
            f'{datetime.now().strftime("%d %b %Y  %H:%M")}'
            f'</span><br>'
            f'<span style="font-size:0.7rem;color:#64748B;">'
            f'User: '
            f'{st.session_state.get("username","—")}'
            f'</span></div>',
            unsafe_allow_html=True)

    # ════════════════════════════
    # TAB 4 — DASHBOARD
    # ════════════════════════════
    with t4:
        sh("📊", "Complete System Dashboard")

        mdata = [
            ("Fleet Demand",
             f"{R['E_rick']:.0f}","kWh/day","c-solar"),
            ("Total Demand",
             f"{R['E_tot']:.0f}","kWh/day",""),
            ("PV Installed",
             f"{R['P_PV']:.1f}","kWp","c-solar"),
            ("Battery Bank",
             f"{R['Ci_kWh']:.0f}","kWh","c-blue"),
            ("Inverter",
             f"{R['P_invS']}","kVA",""),
            ("Annual PV Yield",
             f"{R['Eann']/1e3:.1f}","MWh/yr","c-green"),
            ("Self-Sufficiency",
             f"{R['pv_pct']:.1f}","%","c-green"),
            ("LCOE",
             f"{R['LCOE']:.0f}","TZS/kWh","c-solar"),
            ("NPV (25yr)",
             f"{R['NPV']/1e6:.1f}","M TZS","c-green"),
            ("IRR",
             f"{R['IRR']*100:.1f}","%","c-blue"),
            ("Payback",
             f"{R['SPP']:.1f}","years",""),
            ("CO₂ Saved",
             f"{R['CO2a']:.1f}","tCO₂/yr","c-green"),
        ]
        rows = [mdata[i:i+4] for i in range(0,12,4)]
        for row in rows:
            cols = st.columns(4)
            for col,(lbl,val,unit,cc) in zip(cols,row):
                col.markdown(mc(lbl,val,unit,cc),
                             unsafe_allow_html=True)
            st.markdown(
                "<div style='height:0.4rem'></div>",
                unsafe_allow_html=True)

        divider()
        sh("📋", "Complete Results Summary")
        st.dataframe(te,
                     use_container_width=True,
                     hide_index=True)

        divider()
        sh("💾", "Download All Results")
        da, db, dc = st.columns(3)
        da.download_button(
            "⬇️  Excel Report",
            data=xl,
            file_name=f"solar_brt_"
                      f"{datetime.now().strftime('%Y%m%d')}"
                      f".xlsx",
            mime="application/vnd.openxmlformats-officedocument"
                 ".spreadsheetml.sheet",
            use_container_width=True)
        db.download_button(
            "⬇️  CSV Summary",
            data=te.to_csv(index=False).encode(),
            file_name=f"solar_brt_"
                      f"{datetime.now().strftime('%Y%m%d')}"
                      f".csv",
            mime="text/csv",
            use_container_width=True)
        dc.download_button(
            "⬇️  Model (.pkl)",
            data=pkl_b,
            file_name=f"solar_brt_model_"
                      f"{datetime.now().strftime('%Y%m%d')}"
                      f".pkl",
            mime="application/octet-stream",
            use_container_width=True)

# ══════════════════════════════════════════════════════
# PAGE 3 — DATA MANAGEMENT
# ══════════════════════════════════════════════════════
def page_data():
    pb("📂", "Data Management",
       "Upload dataset — run predictions — download results")
    dark_mpl()

    t_up, t_dl, t_pkl = st.tabs([
        "⬆️  Upload Dataset",
        "⬇️  Download Results",
        "🔁  Load / Save Model (.pkl)",
    ])

    with t_up:
        sh("⬆️", "Upload Your Dataset")
        ib("Supported: "
           "<b>Excel (.xlsx .xls)</b> · "
           "<b>CSV (.csv)</b> · "
           "<b>JSON (.json)</b> · "
           "<b>PKL (.pkl)</b>")

        upl = st.file_uploader(
            "Drop file here",
            type=['xlsx','xls','csv','json','pkl'],
            label_visibility="collapsed")

        if upl:
            ext = upl.name.split('.')[-1].lower()
            try:
                if ext in ('xlsx','xls'):
                    xls = pd.ExcelFile(upl)
                    st.success(
                        f"✓  Excel loaded — "
                        f"{len(xls.sheet_names)} sheet(s)")
                    sh_sel = st.selectbox(
                        "Select sheet", xls.sheet_names)
                    df_up = pd.read_excel(
                        upl, sheet_name=sh_sel)
                elif ext == 'csv':
                    df_up = pd.read_csv(upl)
                    st.success(
                        f"✓  CSV loaded — "
                        f"{len(df_up)} rows × "
                        f"{len(df_up.columns)} columns")
                elif ext == 'json':
                    df_up = pd.read_json(upl)
                    st.success(
                        f"✓  JSON — {len(df_up)} records")
                elif ext == 'pkl':
                    obj = pickle.load(upl)
                    st.success("✓  PKL model loaded")
                    if isinstance(obj, dict):
                        st.json({k:str(v)[:80]
                                 for k,v in obj.items()})
                    st.stop()

                divider()
                sh("👁️", "Data Preview")
                st.dataframe(df_up.head(20),
                             use_container_width=True)

                ia, ib2, ic = st.columns(3)
                ia.metric("Rows",    df_up.shape[0])
                ib2.metric("Columns",df_up.shape[1])
                ic.metric("Missing",
                          int(df_up.isnull().sum().sum()))

                num = df_up.select_dtypes(include=np.number)
                if not num.empty:
                    divider()
                    sh("📊", "Descriptive Statistics")
                    st.dataframe(num.describe().round(4),
                                 use_container_width=True)

                divider()
                sh("🔬", "Run Model from Uploaded Data")
                wb("System detects parameters automatically. "
                   "Override below if needed.")

                cl = {c.lower():c for c in df_up.columns}
                def _g(keys, default):
                    for k in keys:
                        for ck,orig in cl.items():
                            if k in ck:
                                try:
                                    v = pd.to_numeric(
                                        df_up[orig],
                                        errors='coerce'
                                    ).dropna()
                                    if len(v):
                                        return float(
                                            v.mean())
                                except: pass
                    return default

                nd  = _g(['n_rick','fleet'], 10)
                ed  = _g(['energy per','kwh'], 8.0)
                frd = _g(['freq'], 1.5)
                dd  = _g(['distance','km'], 105.0)
                bvd = _g(['voltage'], 76.8)
                bad = _g(['capacity','ah'], 150.0)

                xa, xb = st.columns(2)
                with xa:
                    n_u  = st.number_input(
                        "Rickshaws", 1, 100,
                        max(1,int(nd)))
                    E_u  = st.number_input(
                        "Energy/charge kWh",
                        1.0, 30.0, float(ed), 0.5)
                    fr_u = st.slider(
                        "Freq/day", 1.0, 2.0,
                        min(2.0,max(1.0,float(frd))),
                        0.5)
                with xb:
                    d_u  = st.number_input(
                        "Distance km",
                        20.0, 200.0, float(dd), 5.0)
                    bv_u = st.number_input(
                        "Battery V",
                        24.0, 120.0, float(bvd), 4.8)
                    ba_u = st.number_input(
                        "Battery Ah",
                        50.0, 400.0, float(bad), 10.0)

                if st.button(
                        "▶  Run Model on Uploaded Data",
                        use_container_width=True):
                    pu = dict(
                        n=int(n_u), E_ch=E_u,
                        freq=fr_u, dist=d_u,
                        batV=bv_u, batAh=ba_u,
                        batUnit=200, DoD=0.80, Vdc=48,
                        PSHmin=4.5464, PSHann=5.6245,
                        tilt=6.83, Wpan=400,
                        eta=0.77, PR=0.80,
                        Aroof=1086.59, E_term=218.85,
                        cWp=600, cBat=1200000,
                        cInv=480000, cMppt=600000,
                        cChg=3000000, tariff=289.99,
                        om=0.015, batRep=7,
                        disc=0.10, deg=0.005,
                        exch=2400,
                    )
                    with st.spinner("Running…"):
                        Ru = run_model(pu)
                        st.session_state['R'] = Ru
                        st.session_state['p'] = pu
                    gb("✅  Done — go to "
                       "<b>Model & Predictions</b> "
                       "to see full results")
                    q1,q2,q3,q4 = st.columns(4)
                    for col,lbl,val,unit in [
                        (q1,"PV",
                         f"{Ru['P_PV']:.1f}","kWp"),
                        (q2,"Battery",
                         f"{Ru['Ci_kWh']:.0f}","kWh"),
                        (q3,"LCOE",
                         f"{Ru['LCOE']:.0f}",
                         "TZS/kWh"),
                        (q4,"NPV",
                         f"{Ru['NPV']/1e6:.1f}",
                         "M TZS"),
                    ]:
                        col.markdown(
                            mc(lbl,val,unit,"c-solar"),
                            unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error reading file: {e}")

    with t_dl:
        sh("⬇️", "Download Results")
        if 'R' not in st.session_state:
            wb("No results yet. Run the model first.")
        else:
            R2   = st.session_state['R']
            p2   = st.session_state.get('p', {})
            ex2  = p2.get('exch', 2400)
            gb("Results are ready for download.")

            te2 = pd.DataFrame({
                'Category':[
                    'Obj1','Obj1','Obj1','Obj1',
                    'Obj2','Obj2','Obj2','Obj2','Obj2',
                    'Obj3','Obj3','Obj3','Obj3',
                ],
                'Indicator':[
                    'Fleet daily demand',
                    'Battery energy',
                    'Specific energy',
                    'LPSP',
                    'PV installed',
                    'Battery installed',
                    'Inverter',
                    'Annual yield',
                    'Self-sufficiency',
                    'CAPEX',
                    'LCOE',
                    'NPV',
                    'IRR',
                ],
                'Value':[
                    f"{R2['E_rick']:.1f} kWh/day",
                    f"{R2['bat_kwh']:.2f} kWh",
                    f"{R2['spec_e']:.1f} Wh/km",
                    f"{R2['LPSP']:.4f}%",
                    f"{R2['P_PV']:.2f} kWp",
                    f"{R2['Ci_kWh']:.1f} kWh",
                    f"{R2['P_invS']} kVA",
                    f"{R2['Eann']:,.1f} kWh/yr",
                    f"{R2['pv_pct']:.1f}%",
                    f"TZS {R2['CAP']/1e6:.2f}M",
                    f"{R2['LCOE']:.2f} TZS/kWh",
                    f"TZS {R2['NPV']/1e6:.2f}M",
                    f"{R2['IRR']*100:.1f}%",
                ],
            })
            mb2 = pd.DataFrame({
                'Month':  MONTHS,
                'PV_kWh': [f"{e:.1f}"
                            for e in R2['E_pvm']],
                'Dem_kWh':[f"{d:.1f}"
                            for d in R2['E_dem']],
            })
            xl2 = to_excel({
                'Summary':   te2,
                'Monthly':   mb2,
                'Cash_Flow': pd.DataFrame({
                    'Year':       R2['yrs'].tolist(),
                    'Net_CF_TZS': R2['cf'].tolist(),
                    'Cum_NPV_TZS':R2['cnpv'][1:].tolist(),
                }),
            })
            pkl2 = to_pkl({
                'params':   p2,
                'results':  R2,
                'saved_at': datetime.now().isoformat(),
            })
            da,db2,dc2 = st.columns(3)
            da.download_button(
                "⬇️  Excel (.xlsx)", data=xl2,
                file_name=f"brt_results_"
                          f"{datetime.now().strftime('%Y%m%d')}"
                          f".xlsx",
                mime="application/vnd.openxmlformats-"
                     "officedocument.spreadsheetml.sheet",
                use_container_width=True)
            db2.download_button(
                "⬇️  CSV (.csv)",
                data=te2.to_csv(index=False).encode(),
                file_name=f"brt_results_"
                          f"{datetime.now().strftime('%Y%m%d')}"
                          f".csv",
                mime="text/csv",
                use_container_width=True)
            dc2.download_button(
                "⬇️  Model (.pkl)", data=pkl2,
                file_name=f"solar_brt_model_"
                          f"{datetime.now().strftime('%Y%m%d')}"
                          f".pkl",
                mime="application/octet-stream",
                use_container_width=True)

            divider()
            sh("📋", "Preview")
            st.dataframe(te2,
                         use_container_width=True,
                         hide_index=True)

    with t_pkl:
        sh("🔁", "Load or Save Model (.pkl)")
        cl2, cr2 = st.columns(2)
        with cl2:
            st.markdown("**Load a previous model**")
            ib("Upload a <code>.pkl</code> file to "
               "restore all results.")
            pkl_up = st.file_uploader(
                "Upload .pkl",
                type=['pkl'], key="pkl_load",
                label_visibility="collapsed")
            if pkl_up:
                try:
                    lm = pickle.load(pkl_up)
                    if ('params' in lm
                            and 'results' in lm):
                        st.session_state['R'] = \
                            lm['results']
                        st.session_state['p'] = \
                            lm['params']
                        saved = lm.get(
                            'saved_at','unknown')
                        gb(f"✅  Restored — "
                           f"saved at: {saved}")
                        Rl = lm['results']
                        l1,l2,l3,l4 = st.columns(4)
                        for col,lbl,val in [
                            (l1,"PV",
                             f"{Rl['P_PV']:.1f} kWp"),
                            (l2,"NPV",
                             f"TZS "
                             f"{Rl['NPV']/1e6:.1f}M"),
                            (l3,"IRR",
                             f"{Rl['IRR']*100:.1f}%"),
                            (l4,"LCOE",
                             f"{Rl['LCOE']:.0f} "
                             f"TZS/kWh"),
                        ]:
                            col.markdown(
                                mc(lbl,val,"","c-solar"),
                                unsafe_allow_html=True)
                    else:
                        st.warning(
                            "Structure not recognised.")
                        st.json({k:str(v)[:60]
                                 for k,v in lm.items()})
                except Exception as e:
                    st.error(f"Could not load: {e}")

        with cr2:
            st.markdown("**Save current model**")
            ib("Save all results to a "
               "<code>.pkl</code> file.")
            if 'R' in st.session_state:
                ps = to_pkl({
                    'params':  st.session_state['p'],
                    'results': st.session_state['R'],
                    'saved_at':
                        datetime.now().isoformat(),
                    'user': st.session_state.get(
                        'username',''),
                })
                st.download_button(
                    "⬇️  Save Current Model (.pkl)",
                    data=ps,
                    file_name=f"solar_brt_model_"
                              f"{datetime.now().strftime('%Y%m%d_%H%M')}"
                              f".pkl",
                    mime="application/octet-stream",
                    use_container_width=True)
            else:
                wb("Run the model first before saving.")

# ══════════════════════════════════════════════════════
# MAIN ROUTER
# ══════════════════════════════════════════════════════
def main():
    if 'authenticated' not in st.session_state:
        st.session_state['authenticated'] = False
    if not st.session_state['authenticated']:
        page_login()
        return

    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;
                    padding:0.9rem 0 0.6rem 0;">
          <span style="font-size:1.9rem;">☀️</span><br>
          <span style="font-family:'Space Grotesk',
                sans-serif;font-size:0.92rem;
                font-weight:600;color:#F0F6FF;">
            Solar PV BRT System
          </span><br>
          <span style="font-size:0.68rem;color:#64748B;">
            Gerezani Terminal · DIT 2026
          </span>
        </div>
        <hr class="div">""", unsafe_allow_html=True)

        st.markdown(
            "<span style='font-size:0.68rem;"
            "letter-spacing:0.1em;text-transform:uppercase;"
            "color:#F59E0B;font-weight:600;'>"
            "Navigation</span>",
            unsafe_allow_html=True)

        page = st.radio(
            "",
            ["🔬  Model & Predictions",
             "📂  Data Management"],
            label_visibility="collapsed")

        st.markdown('<hr class="div">',
                    unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-size:0.7rem;color:#475569;"
            f"text-align:center;'>Signed in as "
            f"<b style='color:#F59E0B'>"
            f"{st.session_state.get('username','')}"
            f"</b></p>",
            unsafe_allow_html=True)

        if st.button("Sign Out",
                     use_container_width=True):
            st.session_state.clear()
            st.rerun()

    if "Model" in page:
        page_model()
    else:
        page_data()

if __name__ == "__main__":
    main()
import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":10,"axes.unicode_minus":False,
                     "axes.edgecolor":"#999999","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666"})
INK="#191919"; INK2="#666666"; GRID="#e6e6e6"; RED="#ec4647"; BLUE="#257de0"; ORANGE="#f47230"; FAINT="#c8c8c8"
import os, sys, csv
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,"src"))
from husimi import scal
rng=np.random.default_rng(3)

# ---------------- honeycomb + monomer-dimer sampler ----------------
L=10
a1=np.array([np.sqrt(3),0.]); a2=np.array([np.sqrt(3)/2,1.5]); dB=np.array([0,1.])
def A(i,j): return (i%L)+L*(j%L)
PA=np.array([i*a1+j*a2 for j in range(L) for i in range(L)]); PB=PA+dB
links=[]  # (a,b,shift vector for drawing from A)
for j in range(L):
    for i in range(L):
        a=A(i,j); R=i*a1+j*a2
        links+=[(a,A(i,j),dB),(a,A(i+1,j-1),np.array([np.sqrt(3)/2,-.5])),(a,A(i,j-1),np.array([-np.sqrt(3)/2,-.5]))]
NL=len(links); NV=L*L
def sample(x,sweeps=3000):
    n=np.zeros(NL,int); dA=np.zeros(NV,int); dBv=np.zeros(NV,int)
    for l,(a,b,_) in enumerate(links):       # columnar start
        if l%3==0: n[l]=1; dA[a]=1; dBv[b]=1
    won=1/(1+np.exp(2*x/3)); woff=1/(1+np.exp(-2*x/3))
    for _ in range(sweeps*NL):
        l=rng.integers(NL); a,b,_s=links[l]
        if n[l]:
            if rng.random()<woff: n[l]=0; dA[a]=0; dBv[b]=0
        elif dA[a]==0 and dBv[b]==0 and rng.random()<won: n[l]=1; dA[a]=1; dBv[b]=1
    return n,dA,dBv
def draw_honey(ax,n,dA,dBv,title):
    ax.set_aspect("equal"); ax.axis("off")
    xmin,xmax,ymin,ymax=4.0,15.5,3.0,11.5
    for l,(a,b,s) in enumerate(links):
        p=PA[a]; q=p+s
        if not(xmin-1<p[0]<xmax+1 and ymin-1<p[1]<ymax+1): continue
        if n[l]: ax.plot([p[0],q[0]],[p[1],q[1]],color=INK,lw=4.2,solid_capstyle="round",zorder=3)
        else: ax.plot([p[0],q[0]],[p[1],q[1]],color=FAINT,lw=0.9,zorder=1)
        m=(p+q)/2; u=(q-p)/np.linalg.norm(q-p)*(1 if n[l] else -1)*0.17   # kagome spin: toward B if dimer
        ax.annotate("",xy=m+u,xytext=m-u,arrowprops=dict(arrowstyle="-|>",color=INK2 if n[l] else "#aaaaaa",lw=0.8,mutation_scale=7),zorder=4)
    for v in range(NV):
        for P,dd,c,sg in [(PA[v],dA[v],RED,"+"),(PB[v],dBv[v],BLUE,"−")]:
            if not(xmin<P[0]<xmax and ymin<P[1]<ymax): continue
            if dd==0:
                ax.add_patch(Circle(P,0.27,color=c,zorder=5,ec="white",lw=1.2))
                ax.text(P[0],P[1]-0.02,sg,color="white",ha="center",va="center",fontsize=9,fontweight="bold",zorder=6)
            else: ax.add_patch(Circle(P,0.07,color=INK2,zorder=5))
    ax.set_xlim(xmin,xmax); ax.set_ylim(ymin,ymax); ax.set_title(title,fontsize=10.5,loc="left",color=INK)

fig=plt.figure(figsize=(16,16.2))
gs=fig.add_gridspec(3,3,height_ratios=[1,1.02,0.92],hspace=0.30,wspace=0.16,left=0.04,right=0.985,top=0.925,bottom=0.04)
fig.suptitle("[111] 자기장 속 최근접 스핀 얼음: 모형계, 벌집 단량체–이량체 대응, 동역학",fontsize=15,x=0.04,y=0.975,ha="left",color=INK)

# ---------------- (a) tetrahedra 3D ----------------
ax=fig.add_subplot(gs[0,0],projection="3d"); ax.set_axis_off()
a=1.0; r=a/np.sqrt(3); h=np.sqrt(2/3)*a
B=[np.array([r*np.cos(t),r*np.sin(t),0]) for t in np.deg2rad([-90,30,150])]
apU=np.array([0,0,h]); cU=np.array([0,0,h/4])
B1=B[0]; Bd=[B1,2*B1-B[1],2*B1-B[2]]; apD=np.array([2*B1[0],2*B1[1],-h]); cD=np.array([2*B1[0],2*B1[1],-h/4])
def tet(ax,base,ap,col):
    faces=[[base[0],base[1],base[2]],[base[0],base[1],ap],[base[1],base[2],ap],[base[2],base[0],ap]]
    ax.add_collection3d(Poly3DCollection(faces,facecolor=col,edgecolor="#888888",lw=0.8,alpha=0.13))
tet(ax,B,apU,RED); tet(ax,Bd,apD,BLUE)
def spin(ax,v,c,inward,col=INK):
    e=(v-c)/np.linalg.norm(v-c); d=-e if inward else e; L_=0.42
    p0=v-d*L_/2; ax.quiver(*p0,*(d*L_),color=col,lw=2.2,arrow_length_ratio=0.35)
# kagome-ice config: up: apical out, B[1],B[2] in, B1 out (dimer); down: apical in (spin points up), B1 in, others out
spin(ax,apU,cU,False,ORANGE); spin(ax,B[1],cU,True); spin(ax,B[2],cU,True); spin(ax,B1,cU,False,INK)
spin(ax,apD,cD,True,ORANGE); spin(ax,Bd[1],cD,False); spin(ax,Bd[2],cD,False)
ax.quiver(-0.95,-0.2,-0.6,0,0,1.0,color=ORANGE,lw=2.5,arrow_length_ratio=0.15)
ax.text(-0.95,-0.2,0.5,"H ∥ [111]",color=ORANGE,fontsize=10)
ax.text(*(apU+[0.08,0,0.22]),"꼭짓점 스핀",fontsize=8.5,color=INK2)
ax.text2D(0.06,0.36,"바닥면(카고메) 스핀 →",transform=ax.transAxes,fontsize=8.5,color=INK2)
ax.text(*(B1+[0.25,0,-0.12]),"공유 스핀 = 다이머",fontsize=8.5,color=INK)
ax.text(*(cU+[0.25,0.1,0.25]),"위 사면체 (A)",fontsize=9,color=RED)
ax.text(*(cD+[0.3,0,-0.3]),"아래 사면체 (B)",fontsize=9,color=BLUE)
ax.view_init(elev=14,azim=-62); ax.set_box_aspect((1.6,1.2,1.4))
ax.set_xlim(-1,1.1); ax.set_ylim(-1.5,0.6); ax.set_zlim(-0.95,0.95)
ax.set_title("(a) 카고메 얼음 상태의 사면체 한 쌍\n둘 다 2in2out · 꼭짓점 스핀은 장에 고정",fontsize=10.5,loc="left",color=INK)

# ---------------- (b) vertex types ----------------
ax=fig.add_subplot(gs[0,1]); ax.axis("off"); ax.set_xlim(0,4.6); ax.set_ylim(-0.2,4.3); ax.set_aspect("equal")
ax.set_title("(b) 벌집 꼭짓점 = 사면체, 링크 = 바닥면 스핀\n다이머 = 위 사면체 밖(아래 사면체 안)을 향한 스핀",fontsize=10.5,loc="left",color=INK)
info=[("d = 0","3in1out (A) / 1in3out (B)","단일 모노폴 · ε = 0",RED),
      ("d = 1","2in2out (얼음 규칙)","ε = −2J (바닥상태)",INK2),
      ("d = 2","1in3out (A) / 3in1out (B)","반대 부호 모노폴 · ε = 0",INK2),
      ("d = 3","0in4out (A) / 4in (B)","이중 모노폴 · ε = 6J",INK2)]
ang=np.deg2rad([90,210,330])
for k,(t1,t2,t3,c) in enumerate(info):
    y=3.55-k*1.0; P=np.array([0.45,y])
    for m,t in enumerate(ang):
        q=P+0.36*np.array([np.cos(t),np.sin(t)])
        ax.plot([P[0],q[0]],[P[1],q[1]],color=INK if m<k else FAINT,lw=4 if m<k else 1.2,solid_capstyle="round")
    ax.add_patch(Circle(P,0.08 if k else 0.14,color=c if k==0 else INK2,zorder=4))
    ax.text(1.0,y+0.13,t1,fontsize=11,color=INK,fontweight="bold",va="center")
    ax.text(1.65,y+0.13,t2,fontsize=9.5,color=INK,va="center")
    ax.text(1.65,y-0.2,t3,fontsize=9.5,color=INK2,va="center")
ax.text(0.05,-0.05,"다이머 하나당 Zeeman 비용 2H/3  ⇒  유효 꼭짓점 에너지 ε_d + d·H/3",fontsize=9.5,color=INK)

# ---------------- (c) effective levels vs H ----------------
ax=fig.add_subplot(gs[0,2]); Hs=np.linspace(0,8,200)
ax.axvspan(0,6,color="#f3f3f3",lw=0); ax.text(1.2,4.65,"카고메 얼음 고원",color=INK2,fontsize=9.5); ax.text(6.2,1.9,"포화\n(모노폴 결정)",color=INK2,fontsize=9.5,va="top")
ax.axhline(0,color=INK2,lw=1.2); ax.text(0.15,0.12,"d = 1 (기준)",fontsize=9,color=INK2)
ax.plot(Hs,2-Hs/3,color=RED,lw=2); ax.text(0.5,0.75,"d = 0 :  Δm = (H_c − H)/3",color=RED,fontsize=9.5)
ax.plot(Hs,2+Hs/3,color=BLUE,lw=2); ax.text(1.8,3.35,"d = 2 :  2J + H/3",color=BLUE,fontsize=9.5)
ax.axvline(6,color=INK,lw=1,ls=(0,(3,3))); ax.text(6.08,-0.9,"H_c = 6J",fontsize=9.5,color=INK)
ax.set_xlim(0,8); ax.set_ylim(-1.2,5); ax.set_xlabel("H / J"); ax.set_ylabel("d = 1 대비 유효 에너지 / J")
ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_title("(c) 결함 에너지: 모노폴 틈이 H_c에서 선형으로 닫힘",fontsize=10.5,loc="left",color=INK)

# ---------------- (d,e,f) snapshots ----------------
meta={-4:"고원 쪽",0:"임계장",4:"포화 쪽"}
_G=list(csv.DictReader(open(os.path.join(ROOT,"data","G_scaling.csv"))))
_Lm=max(int(r["L"]) for r in _G)
_G={float(r["x"]):r for r in _G if int(r["L"])==_Lm}   # stage-4 ensemble (T2): measured rho_m and G = tau_int
for col,x in enumerate([-4,0,4]):
    ax=fig.add_subplot(gs[1,col]); n,dA,dBv=sample(x)
    nm=meta[x]; rho=float(_G[x]["rho_m"]); G=float(_G[x]["tau_int"]); S=scal(x)[0]
    draw_honey(ax,n,dA,dBv,f"({'def'[col]}) {nm}  x = (H − H_c)/T = {x:+d}".replace("+0","0")+f"\nS = {S:.3f} k_B/스핀 · ρ_m = {rho:.2f} · τ/$\\tau_0$ ≈ {G:.2g}")
# legend for snapshots
lax=fig.add_axes([0.04,0.352,0.9,0.02]); lax.axis("off")
lax.plot([0.0,0.025],[0.5,0.5],color=INK,lw=4); lax.text(0.03,0.5,"다이머 (위 사면체 밖을 향한 바닥면 스핀)",va="center",fontsize=9.5)
lax.scatter([0.33],[0.5],s=90,color=RED,ec="white"); lax.text(0.34,0.5,"+ 모노폴 (A, d=0)",va="center",fontsize=9.5)
lax.scatter([0.47],[0.5],s=90,color=BLUE,ec="white"); lax.text(0.48,0.5,"− 모노폴 (B, d=0)",va="center",fontsize=9.5)
lax.text(0.61,0.5,"작은 화살표 = 카고메 스핀의 면내 성분 · 꼭짓점 스핀은 모두 장 방향으로 고정",va="center",fontsize=9.5,color=INK2)
lax.set_xlim(0,1); lax.set_ylim(0,1)

# ---------------- (g) dynamics schematic ----------------
ax=fig.add_subplot(gs[2,0]); ax.axis("off"); ax.set_xlim(-0.3,9.3); ax.set_ylim(-0.6,7.6)
ax.set_title("(g) 결함 동역학의 비대칭",fontsize=10.5,loc="left",color=INK)
def chain(y,dim,label,x0=0.0,N=10):
    xs=x0+np.arange(N)*0.95
    for k in range(N-1):
        on=k in dim
        ax.plot([xs[k],xs[k+1]],[y,y],color=INK if on else FAINT,lw=4 if on else 1.2,solid_capstyle="round",zorder=2)
    deg=np.zeros(N,int)
    for k in dim: deg[k]+=1; deg[k+1]+=1
    for k in range(N):
        if deg[k]==0:
            c=RED if k%2==0 else BLUE
            ax.add_patch(Circle((xs[k],y),0.2,color=c,zorder=4,ec="white",lw=1))
            ax.text(xs[k],y-0.02,"+" if k%2==0 else "−",color="white",ha="center",va="center",fontsize=8,fontweight="bold",zorder=5)
        else: ax.add_patch(Circle((xs[k],y),0.06,color=INK2,zorder=4))
    ax.text(x0+N*0.95-0.1,y,label,fontsize=8.5,color=INK2,va="center")
ax.text(-0.25,7.25,"고원 쪽: 결함 = 보존되는 전하",fontsize=10,color=INK,fontweight="bold")
chain(6.5,[0,2,4,6,8],"")
chain(5.6,[0,2,6,8],"")
chain(4.7,[0,2,5,8],"")
ax.text(-0.25,6.5,"①",fontsize=9,va="center",ha="right"); ax.text(-0.25,5.6,"②",fontsize=9,va="center",ha="right"); ax.text(-0.25,4.7,"③",fontsize=9,va="center",ha="right")
ax.text(-0.25,3.95,"① → ② 다이머 제거: ± 쌍 생성 (2Δm)\n② → ③ 이웃 다이머 회전으로 − 전하가 두 칸 이동 (장벽 2Δm)\n홀로 사라질 수 없어 반대 전하를 만나야 소멸 ⇒ τ ∝ 1/(D ρ_m)",fontsize=8.8,color=INK,va="top")
ax.text(-0.25,1.75,"포화 쪽: 결함 = 중성 다이머",fontsize=10,color=INK,fontweight="bold")
chain(1.0,[],""); chain(0.1,[4],"")
ax.text(-0.25,1.0,"①",fontsize=9,va="center",ha="right"); ax.text(-0.25,0.1,"②",fontsize=9,va="center",ha="right")
ax.text(-0.25,-0.45,"한 번에 생기고 한 번에 사라짐 (비용 2|Δm|, 소멸 비율 O(1)) ⇒ τ ≈ $\\tau_0$",fontsize=8.8,color=INK,va="center")

# ---------------- (h) G(x) ----------------
# stage-4 ensemble data (data/G_scaling.csv from T2, largest L, points passing all checks)
from pesc import P_esc
ax=fig.add_subplot(gs[2,1])
Grows=[r for r in csv.DictReader(open(os.path.join(ROOT,"data","G_scaling.csv")))]
Lmax=max(int(r["L"]) for r in Grows)
Grows=sorted([r for r in Grows if int(r["L"])==Lmax and r["ok"]=="1"],key=lambda r:float(r["x"]))
xs=np.array([float(r["x"]) for r in Grows]); G=np.array([float(r["tau_fit"]) for r in Grows]); dG=np.array([float(r["dtau_fit"]) for r in Grows])
ax.errorbar(xs,G,dG,color=BLUE,lw=2,marker="o",ms=5,mec="white",mew=1)
fA=[r for r in csv.DictReader(open(os.path.join(ROOT,"data","T2_fits.csv"))) if r["section"]=="G_P6prime" and int(r["L"])==Lmax
    and r["x_max"]=="-3" and r["c"]=="geo" and r["estimator"]=="tail"]
pl=[r for r in Grows if float(r["x"])<=-3]
if fA and pl:
    xp=np.array([float(r["x"]) for r in pl]); rp=np.array([float(r["rho_m"]) for r in pl])
    ax.semilogy(xp,np.exp(float(fA[0]["value"]))*rp/P_esc(rp)*np.exp(4*np.abs(xp)/3),color=INK2,lw=1,ls=(0,(4,3)))
    ax.text(-11.5,3,r"$A\,(\rho_m/P_{esc})\,e^{4|x|/3}$",fontsize=10,color=INK2)
ax.set_yscale("log")
ax.axvline(0,color=INK,lw=1,ls=(0,(3,3)))
ax.text(-7.0,3e4,"고원: 느림",fontsize=9.5,color=INK); ax.text(3.2,3e4,"포화: τ ≈ $\\tau_0$",fontsize=9.5,color=INK)
ax.set_ylim(0.3,3e5); ax.set_xlabel("x = (H − H_c) / T"); ax.set_ylabel("자화 완화 시간 τ / $\\tau_0$")
ax.grid(color=GRID,lw=0.6,which="major"); ax.set_axisbelow(True)
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_title(f"(h) scaling 함수 G(x) = τ/$\\tau_0$ (연속 시간 Glauber, L = {Lmax}, 복제본 8개)",fontsize=10.5,loc="left",color=INK)

# ---------------- (i) E_a(H) ----------------
# stage-4 ensemble data (data/Ea_fits.csv from T1, L = 16)
ax=fig.add_subplot(gs[2,2])
Hh=np.linspace(0.3,6,300); Dm=(6-Hh)/3; Ep=8/7*Dm+np.minimum(2*Dm,2*Hh/3)
ax.plot(Hh,Ep,color=INK,lw=1.0,ls=(0,(4,3)),label="점근식  (8/7)Δm + min(2Δm, 2H/3)")
Erows=list(csv.DictReader(open(os.path.join(ROOT,"data","Ea_fits.csv"))))
Hm=np.array([float(r["H"]) for r in Erows]); Er=np.array([float(r["Ea_raw"]) for r in Erows]); dEr=np.array([float(r["dEa_raw"]) for r in Erows])
Ed=np.array([float(r["Ea_P6prime_cgeo"]) if r["Ea_P6prime_cgeo"] else np.nan for r in Erows])
hi=Hm>=2
ax.errorbar(Hm[hi],Er[hi],dEr[hi],ls="none",marker="o",ms=8,color=BLUE,mec="white",mew=1.2,label="측정 (L = 16, H ≥ 2J)")
ax.errorbar(Hm[~hi],Er[~hi],dEr[~hi],ls="none",marker="o",ms=7,mfc="white",mec=FAINT,color=FAINT,mew=1.5,label="측정 (H < 2J, 주장 범위 밖)")
ax.plot(Hm[hi],Ed[hi],ls="none",marker="D",ms=6,mfc="white",mec=ORANGE,mew=1.8,label="P6′ (측정 ρ_m, c_geo)")
ax.plot([0],[2],marker="s",ms=7,color=INK,ls="none"); ax.text(0.15,1.75,"H = 0 (3차원): 2J",fontsize=8.5,color=INK2)
ax.annotate("H_c/2 부근 최대",xy=(3,3.42),xytext=(3.5,3.85),fontsize=9,color=INK,arrowprops=dict(arrowstyle="-",color=INK2,lw=0.8))
ax.set_xlim(-0.2,6.2); ax.set_ylim(0,4.2); ax.set_xlabel("H / J"); ax.set_ylabel("완화 장벽 E_a / J")
ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=8.5,loc="lower left")
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_title("(i) 전체 모형의 완화 장벽: H_c/2 부근에서 최대인 비단조 곡선",fontsize=10.5,loc="left",color=INK)
fig.savefig(os.path.join(ROOT,"figures","spin_ice_111_model.png"),dpi=170)
fig.savefig(os.path.join(ROOT,"figures","spin_ice_111_model.pdf"))
print("ok")

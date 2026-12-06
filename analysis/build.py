import numpy as np,pickle,scipy.stats as st
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT,WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from bench import FSTAR
R=pickle.load(open('res.pkl','rb'));O=pickle.load(open('out.pkl','rb'))
fids=sorted({k[0] for k in R});main=['HS','IHS','GHS','PSO','GWO','WOA','SH-HS']
M=lambda f,a:R[(f,a)][0]
name=lambda f:f'F{f}' if f<100 else {101:'Spring',102:'Pressure vessel',103:'Welded beam',211:'SR-Ellip',212:'SR-Rastr',213:'SR-Ackley',214:'SR-Rosen'}[f]
mr=dict(zip(main,O['main']['mr']));ma=dict(zip(O['abl']['algs'],O['abl']['mr']))
CD=2.949*np.sqrt(7*8/(6*len(fids)))
sig=lambda a:'significantly' if mr[a]-mr['SH-HS']>CD else 'not significantly'
d=Document()
s=d.styles['Normal'];s.font.name='Times New Roman';s.font.size=Pt(11);s.element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman')
for sec in d.sections: sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
def P(t='',b=False,i=False,al=None,sz=None,sp=6):
    p=d.add_paragraph();r=p.add_run(t);r.bold=b;r.italic=i
    if sz:r.font.size=Pt(sz)
    if al=='c':p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    elif al=='j':p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after=Pt(sp);return p
J=lambda t:P(t,al='j')
H=lambda t:P(t,b=True,sz=13,sp=4)
H2=lambda t:P(t,b=True,i=True,sz=11,sp=3)
def EQ(t,n):
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(t+f'        ({n})');r.italic=True;p.paragraph_format.space_after=Pt(6)
def shade(c,color):
    tcPr=c._tc.get_or_add_tcPr();sh=OxmlElement('w:shd');sh.set(qn('w:val'),'clear');sh.set(qn('w:fill'),color);tcPr.append(sh)
def TB(rows,fs=8,hdr=True,boldmin=None,widths=None):
    t=d.add_table(rows=len(rows),cols=len(rows[0]));t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,row in enumerate(rows):
        for j,v in enumerate(row):
            c=t.cell(i,j);c.text='';p=c.paragraphs[0];r=p.add_run(str(v));r.font.size=Pt(fs);p.paragraph_format.space_after=Pt(0)
            if i==0 and hdr: r.bold=True;shade(c,'D9E2F3')
            if boldmin and i>0 and j in boldmin.get(i,[]): r.bold=True
            if widths: c.width=Inches(widths[j])
    d.add_paragraph().paragraph_format.space_after=Pt(2);return t
def fmt(x):
    if x==0:return '0'
    if abs(x)<1e-2 or abs(x)>=1e4:return f'{x:.2e}'
    return f'{x:.4g}'
CAP=lambda t:P(t,b=True,sz=10,al='c',sp=4)
# ---------- title
P('SH-HS: A Success-History Adaptive Harmony Search with Spread-Based Bandwidth and Lévy Exploration for Continuous and Constrained Engineering Optimization',b=True,sz=16,al='c',sp=8)
P('[Author names] · [Affiliation] · [Corresponding author e-mail]',al='c',i=True,sp=10)
H('Abstract')
J(f'Harmony Search (HS) is a simple and widely used metaheuristic, but its fixed control parameters (HMCR, PAR, bw) make it slow and sensitive to tuning on continuous problems, and it stagnates in local optima on multimodal landscapes. This paper proposes SH-HS, an HS variant with five cooperating mechanisms: (i) HMCR, PAR and a bandwidth scale are sampled for every improvisation from distributions whose centres are learned from successful improvisations (success-history adaptation with improvement-weighted Lehmer means); (ii) the pitch-adjustment bandwidth is tied to the per-dimension spread of the harmony memory; (iii) a best-guided pitch adjustment with a rare Lévy jump keeps exploration alive; (iv) a stagnation-triggered restart archives the best solution and resets the parameter memories; and (v) a short final refinement phase intensifies the search around the best solution. SH-HS was compared with HS, IHS, GHS, PSO, GWO and WOA on 23 classical functions, four shifted and rotated functions and three constrained engineering problems (30 independent runs, 30,000 function evaluations each). SH-HS obtained the best average Friedman rank (2.23 versus 3.57 for GWO, the best competitor) and outperformed the original HS on all 30 problems (Wilcoxon rank-sum wins/ties/losses of 30/0/0), IHS (24/2/4) and GHS (24/1/5). Its advantage over GWO (17/2/11), WOA and PSO is not significant under the Nemenyi test: SH-HS is clearly better on multimodal, fixed-dimension and rotated problems, whereas GWO and WOA are better on high-dimensional separable unimodal functions. An ablation study shows that every component contributes, with the spread-based bandwidth and success-history adaptation being the most important and the final refinement the least.')
P('Keywords: harmony search; parameter adaptation; metaheuristics; global optimization; constrained engineering design; Lévy flight',i=True,sz=10)
# ---------- 1
H('1. Introduction')
J('Population-based metaheuristics are the standard tool for black-box, non-convex and non-differentiable optimization. Since the genetic algorithm and particle swarm optimization [13], dozens of nature-inspired methods have appeared, and the field has been criticized for presenting renaming of known mechanisms as new metaphors [11]. The No Free Lunch theorems [10] also imply that no method is best on every problem, so a contribution should state clearly on which class of problems it helps and why.')
J('Harmony Search (HS), introduced by Geem et al. [1], imitates the improvisation of musicians searching for a pleasing harmony. HS has been applied to structural design, scheduling, clustering, feature selection and many other areas [3]. Its search is controlled by the harmony memory consideration rate (HMCR), the pitch adjusting rate (PAR) and the bandwidth (bw). In the original algorithm these values are constants, and the quality of the result depends strongly on them [2]. Fixed bw is especially problematic: a large value prevents fine convergence, a small value makes the search stagnate early.')
J('Several improvements exist. Mahdavi et al. [4] made PAR increase linearly and bw decrease exponentially with the iteration counter (IHS). Omran and Mahdavi [5] replaced the bandwidth by a best-guided pitch adjustment (GHS). Pan et al. [6] and Wang and Huang [7] proposed self-adaptive variants, and Das et al. [8] analysed the exploratory power of HS and proposed a bw tied to the standard deviation of the memory. The common weakness of schedule-based variants is that the schedule depends only on elapsed time, not on whether the search is actually making progress. Parameter-setting-free HS [33] removes the need to set HMCR and PAR, and a differential-mutation adaptive HS [32] adapts PAR and a scale factor through a learning period. To the best of our knowledge, based on a non-exhaustive literature search, no existing HS variant combines improvement-weighted success-history adaptation of three parameters, a memory-spread bandwidth and a stagnation restart that also resets the parameter memories.')
J('This paper combines five ideas in a single, small algorithm called SH-HS. Some ideas have precedents (success-history adaptation was introduced for differential evolution in [17] and [18]; best-guided pitch adjustment in [5]; memory-spread bandwidth in [8]); the contribution is their integration into HS, the stagnation restart with parameter-memory reset, the memory-scaled final refinement, and a controlled study of their individual value. The contributions are:')
for t in ['A success-history mechanism that learns the centres of HMCR, PAR and a bandwidth scale from improvisations that actually replaced the worst harmony.','A bandwidth defined as a scale times the per-dimension standard deviation of the harmony memory, which makes the step size self-adjusting without a time schedule.','A best-guided pitch adjustment with a low-probability Lévy jump, and a stagnation-triggered restart that archives the best solution and resets the parameter memories, which removes most of the stagnation of HS on multimodal problems.','An experimental study on 23 classical functions, 4 shifted/rotated functions and 3 engineering problems with 30 runs, Wilcoxon and Friedman/Nemenyi tests, an ablation study and an honest discussion of where the method fails.']:
    p=d.add_paragraph(t,style='List Number');p.paragraph_format.space_after=Pt(2)
J('The rest of the paper is organized as follows. Section 2 reviews related work, Section 3 presents SH-HS, Section 4 describes the experimental setup, Section 5 reports and discusses the results, and Section 6 concludes.')
# ---------- 2
H('2. Related work')
J('Table 1 summarizes the main HS variants relevant to this study. Reviews of HS theory and applications can be found in [2], [3] and [31]. Hybrids with local search, for example with sequential quadratic programming [9], improve final accuracy but add gradient-based machinery and are outside the scope of this paper. Outside the HS family, we compare with three widely cited swarm methods: PSO [13,14], GWO [15] and WOA [16]. We use their basic published versions with common settings, and note that tuned or improved versions of these methods (for example PSO with time-varying coefficients [29]) may behave differently.')
CAP('Table 1. Summary of HS variants and the gap addressed by SH-HS')
TB([['Method','Year','Main idea','Advantage','Weakness'],
['HS [1]','2001','Constant HMCR, PAR, bw','Simple, few operators','Sensitive to parameters; slow convergence'],
['IHS [4]','2007','PAR increases and bw decreases with time','Better final accuracy than HS','Time-only schedule, same for all problems'],
['GHS [5]','2008','Pitch adjustment copies a value from the best harmony','Fast early progress','Loss of diversity on multimodal problems'],
['SGHS [6]','2010','Self-adaptive HMCR/PAR with learning period, best-guided','Adapts to problem','Several additional parameters'],
['EHS [8]','2011','bw from memory standard deviation','Scale-free step size','Parameters HMCR/PAR still fixed'],
['PSF-HS [33]','2010','Parameter-setting-free: HMCR, PAR adapted from memory contents','No HMCR/PAR tuning','No bandwidth/restart mechanism'],['DMAHS [32]','2020','Differential mutation; PAR and scale factor adapted with a learning period','Adaptive, good on multimodal problems','Learning period; fewer parameters adapted'],['SH-HS (this paper)','2026','Success-history (3 parameters) + spread bw + best-guided pitch + Lévy jump + restart + final refinement','Adaptive, no time schedule, escapes stagnation','Slower fine convergence than GWO/WOA on high-dimensional separable unimodal functions (Section 5)']],fs=8.5)
# ---------- 3
H('3. The proposed SH-HS algorithm')
H2('3.1 Standard harmony search')
J('HS keeps a harmony memory (HM) of HMS solution vectors. In every iteration a new vector x′ is improvised component by component. With probability HMCR the component is taken from a randomly chosen memory vector; with probability PAR it is then slightly modified; otherwise it is drawn uniformly from the search range:')
EQ('x′ⱼ = xʳⱼ  (r ~ U{1,…,HMS}) with prob. HMCR;  x′ⱼ = lbⱼ + rand·(ubⱼ − lbⱼ) with prob. 1 − HMCR',1)
EQ('x′ⱼ ← x′ⱼ + (2·rand − 1)·bw  with prob. PAR (applied only to memory-selected components)',2)
J('If x′ is better than the worst harmony in HM, it replaces it. The algorithm stops after a fixed number of function evaluations (FEs).')
H2('3.2 Success-history parameter adaptation')
J('SH-HS maintains three memory values M_H, M_P and M_S (initialized to 0.9, 0.5 and 0.5). For each improvisation i the control parameters are sampled around them:')
EQ('HMCRᵢ = clip(N(M_H, 0.1²), 0.5, 1),   PARᵢ = clip(Cauchy(M_P, 0.1), 0.01, 1),   sᵢ = clip(Cauchy(M_S, 0.1), 0.05, 1.5)',3)
J('When an improvisation replaces the worst harmony, its three sampled values are stored together with the weight wₖ = f_worst − f(x′ₖ), the achieved improvement. After every HMS improvisations (one “generation”), each memory value is moved towards the weighted Lehmer mean of the stored successful values with learning rate c = 0.1:')
EQ('M ← (1 − c)·M + c·( Σₖ wₖ·pₖ² / Σₖ wₖ·pₖ ),   p ∈ {HMCR, PAR, s}',4)
J('This is the same principle as success-history adaptation in differential evolution [17,18]: parameter values that produce larger improvements are given more influence, and no time schedule is needed.')
H2('3.3 Spread-based bandwidth and best-guided pitch adjustment')
J('Instead of a fixed or time-decaying bw, the bandwidth of dimension j is the sampled scale times the standard deviation σⱼ of that dimension over the current memory (recomputed once per generation). When the memory converges, σⱼ shrinks and the steps shrink with it; when the memory is diverse, steps are large. Pitch adjustment uses either the best harmony (probability 0.5) or the selected one:')
EQ('bwⱼ = sᵢ·σⱼ',5)
EQ('x′ⱼ = xᵇᵉˢᵗⱼ + bwⱼ·N(0,1) with prob. 0.5;  otherwise x′ⱼ = xʳⱼ + bwⱼ·N(0,1)',6)
H2('3.4 Lévy exploration')
J('To reduce stagnation, a memory-selected component is, with probability p_L = 0.02, replaced by a Lévy jump around the best harmony, generated with Mantegna’s method [19]:')
EQ('x′ⱼ = xᵇᵉˢᵗⱼ + 0.01·(ubⱼ − lbⱼ)·L,   L = u / |v|^(1/β),  u ~ N(0, σᵤ²),  v ~ N(0,1),  β = 1.5,  σᵤ ≈ 0.6966',7)
J('All components are clipped to [lb, ub] after improvisation.')
H2('3.5 Stagnation-triggered restart')
J('At the end of each generation the best memory value is compared with its value one generation earlier. If the relative improvement is at most 10⁻⁶ for G = 50 consecutive generations and at least 1,500 evaluations remain, the best solution is stored in an archive, the harmony memory is re-initialized at random, and M_H, M_P and M_S are reset to their initial values. The final result is the best solution found in any restart:')
EQ('stag ← stag + 1 if (f_prev − f_best) ≤ 10⁻⁶·|f_prev|, otherwise stag ← 0;   restart when stag ≥ G = 50',8)
J('Resetting the parameter memories is important: parameters learned in a converged basin (small s, high PAR) are not suitable for a fresh, diverse memory. On unimodal problems where progress continues, the restart never triggers and SH-HS behaves like the variant without restart.')
CAP('Algorithm 1. SH-HS')
p=P('1  Initialize HM with HMS random vectors; evaluate; M_H=0.9, M_P=0.5, M_S=0.5; fes = HMS\n2  while fes < MaxFEs:\n3      (main loop uses 85% of MaxFEs) every HMS improvisations: restart check with Eq. (8) (archive best, re-initialize HM and M);\n         recompute σⱼ for all j; update M_H, M_P, M_S with Eq. (4); clear success archive\n4      sample HMCRᵢ, PAR ᵢ, sᵢ with Eq. (3)\n5      for j = 1..D:\n6          if rand < HMCRᵢ: pick xʳⱼ from HM\n7              if rand < PARᵢ: pitch adjust with Eqs. (5)-(6)\n8              if rand < p_L: Lévy jump with Eq. (7)\n9          else: random value in [lbⱼ, ubⱼ]\n10     clip x′; evaluate; fes = fes + 1\n11     if f(x′) < f(worst): store (HMCRᵢ, PARᵢ, sᵢ, f_worst − f(x′)) in archive; replace worst; update best/worst\n12 final refinement (last 15% of MaxFEs): (1+1)-ES around the best solution, Eq. (9)\n13 return best solution',sz=9);p.runs[0].font.name='Courier New'
H2('3.6 Final refinement phase')
J('The last 15% of the evaluation budget is spent on a short (1+1) evolution-strategy search around the best solution found. Each trial perturbs all components with a Gaussian step whose per-dimension scale is the memory spread σⱼ (normalized by its mean) times a global step size σ; σ starts at the mean memory spread, is multiplied by 1.22 after a success and by 0.95 after a failure (an approximate 1/5 success rule):')
EQ('y = x_best + σ·(σⱼ / mean σ)·N(0, I);  accept if f(y) < f(x_best);  σ ← 1.22σ (success) or 0.95σ (failure)',9)
J('The main HS loop therefore uses 85% of the budget, and all time-dependent quantities of the loop are scaled to that budget. This phase is a standard memetic ingredient; its role here is only to speed up final convergence and to improve rotated and ill-conditioned problems, and the ablation in Section 5.4 shows that its effect is small.')
H2('3.7 Computational complexity')
J('Each improvisation costs O(D) for building the vector plus O(HMS) to update the best and worst indices. Recomputing σⱼ costs O(HMS·D) once per HMS improvisations, which is O(D) amortized per improvisation, and the memory update costs O(HMS) per generation. The total cost is therefore O(MaxFEs·(D + HMS)) plus the cost of the objective function, the same order as HS. The additional memory is O(HMS·D).')
# ---------- 4
H('4. Experimental setup')
J('Benchmarks. We used the 23 classical functions of Yao et al. [20]: F1–F7 unimodal, F8–F13 multimodal with many local optima (D = 30), and F14–F23 fixed-dimension multimodal. Four shifted and rotated functions were added to test non-separable behavior (rotated ellipsoid with condition number 10⁶, rotated Rastrigin, rotated Ackley and rotated Rosenbrock, D = 30, search range [−100, 100]; named SR-Ellip, SR-Rastr, SR-Ackley and SR-Rosen), using a random orthogonal matrix and a random shift. Three constrained engineering problems were added: tension/compression spring design (3 variables, 4 constraints) [26], pressure vessel design (4 variables, 4 constraints, continuous variables) [27] and welded beam design (4 variables, 7 constraints) [28]. Constraints were handled by a static quadratic penalty, f + 10⁷·Σ max(0, gₖ)² [21]. F7 contains random noise as in its standard definition.')
J('Protocol. Every algorithm used the same budget of 30,000 function evaluations and a population/memory size of 30, 30 independent runs per problem (seeds 1000–1029, identical for all algorithms). Table 2 lists the parameters; they were taken from the original papers or common practice and were not tuned per problem. SH-HS parameters were fixed once. Note on possible bias: the restart patience (G = 50) and tolerance were chosen after preliminary 10-run tests on F1, F5, F22 and F23, which are part of the benchmark set, and the refinement fraction (15%) after 8-run tests on F1–F23 and on a separate development instance of the four shifted/rotated functions (different shift and rotation than the reported SR-functions). The reported SR-functions are held-out instances, but F1–F23 are not held out, so some optimistic bias in favor of SH-HS is possible. A design variant that mutated the full vector with a probability (even adaptively) or used differential pitch adjustment gave no net gain in these tests and was discarded. All ablation variants except A6 include the refinement.')
CAP('Table 2. Parameter settings')
TB([['Algorithm','Settings'],
['HS [1]','HMS=30, HMCR=0.9, PAR=0.3, bw=0.01·(ub−lb)'],
['IHS [4]','HMS=30, HMCR=0.95, PAR 0.01→0.99 (linear), bw from 0.05·(ub−lb) to 10⁻⁴·(ub−lb) (exponential; bw_min is relative to the range)'],
['GHS [5]','HMS=30, HMCR=0.9, PAR 0.01→0.99 (linear), pitch value copied from a random dimension of the best harmony'],
['PSO [13,14]','N=30, w 0.9→0.4 (linear), c1=c2=2, vmax=0.2·(ub−lb)'],
['GWO [15]','N=30, a 2→0 (linear)'],
['WOA [16]','N=30, b=1'],
['SH-HS','HMS=30, M_H=0.9, M_P=0.5, M_S=0.5, c=0.1, σ_clip: HMCR∈[0.5,1], PAR∈[0.01,1], s∈[0.05,1.5], p_L=0.02, β=1.5, restart: G=50 generations, tolerance 10⁻⁶; refinement: last 15% of FEs, step factors 1.22/0.95']],fs=8.5,widths=[1.2,5.3])
J('Statistics. For every problem we report the mean and standard deviation (best and worst values are in the supplementary file). Pairwise comparisons used the Wilcoxon rank-sum test at α = 0.05 [24]. Overall ranking used the Friedman test [25] on the per-problem mean values, followed by the Nemenyi critical difference [23]; for k = 7 algorithms and N = 30 problems the critical difference is CD = ' + f'{CD:.2f}' + '. Practical guidance in [22] was followed. Implementation: Python 3 with NumPy and Numba on a single CPU core; the code is provided as supplementary material.')
# ---------- 5
sec=d.add_section(WD_SECTION.NEW_PAGE);sec.orientation=WD_ORIENT.LANDSCAPE;sec.page_width,sec.page_height=sec.page_height,sec.page_width
H('5. Results and discussion')
H2('5.1 Numerical results')
J('Table 3 shows the mean (standard deviation) after 30 runs. The best mean on each problem is in bold. For F8 and F14–F23 lower is better because the optima are negative or positive constants (f* in the second column).')
CAP('Table 3. Mean (standard deviation) over 30 runs, 30,000 FEs')
rows=[['Problem','f*']+main];bm={}
for k,f in enumerate(fids,1):
    ms=[np.mean(M(f,a)) for a in main];rows.append([name(f),fmt(FSTAR[f])]+[f'{fmt(np.mean(M(f,a)))} ({fmt(np.std(M(f,a)))})' for a in main]);bm[k]=[2+int(np.argmin(ms))]
TB(rows,fs=7,boldmin=bm,widths=[0.9,0.7]+[1.2]*7)
sec2=d.add_section(WD_SECTION.NEW_PAGE);sec2.orientation=WD_ORIENT.PORTRAIT;sec2.page_width,sec2.page_height=sec2.page_height,sec2.page_width
H2('5.2 Statistical analysis')
J(f'Table 4 gives the Friedman mean ranks (lower is better). The Friedman test rejects equal performance (χ² = {O["main"]["chi"]:.2f}, p = {O["main"]["p"]:.1e}). SH-HS has the best mean rank ({mr["SH-HS"]:.2f}), followed by GWO ({mr["GWO"]:.2f}), PSO ({mr["PSO"]:.2f}), IHS ({mr["IHS"]:.2f}) and WOA ({mr["WOA"]:.2f}). With CD = {CD:.2f}, SH-HS is {sig("HS")} better than HS, {sig("GHS")} better than GHS, {sig("IHS")} better than IHS, {sig("WOA")} better than WOA, {sig("PSO")} better than PSO (rank difference {mr["PSO"]-mr["SH-HS"]:.2f}) and {sig("GWO")} better than GWO (difference {mr["GWO"]-mr["SH-HS"]:.2f}). The honest reading is: SH-HS is clearly the best of the HS variants and also ahead of WOA, while its rank advantage over GWO and PSO is large in absolute terms but not statistically significant by the Nemenyi test on 30 problems (the per-problem Wilcoxon tests are more favorable, 17 wins and 11 losses against GWO).')
CAP('Table 4. Friedman mean ranks and Wilcoxon rank-sum results of SH-HS (W/T/L = problems where SH-HS is significantly better / not different / significantly worse)')
TB([['Algorithm','Mean rank','SH-HS W/T/L','Mean run time (s)']]+[[a,f'{mr[a]:.2f}']+(['—'] if a=='SH-HS' else [f'{O["wl"][a][0]}/{O["wl"][a][1]}/{O["wl"][a][2]}'])+[f'{O["time"][a]:.3f}'] for a in main],fs=9)
J('Where SH-HS wins and loses. SH-HS has the lowest mean (ties included) on 15 of 30 problems, GWO on 10, WOA on 8 and PSO on 7. Against GWO it is significantly better on 17 problems (F8, F12–F23 and the four shifted/rotated functions; on F14 and F16–F19 the differences are of the order of 10⁻⁸ or smaller and practically negligible, while on F12, F13, F15, F20–F23 and the rotated functions they are substantial) and significantly worse on 11 (F1–F5, F7, F9–F11, pressure vessel and welded beam). GWO and WOA reach near-zero errors on the unimodal functions F1–F4 and on F9–F11, where SH-HS reaches 10⁻¹²–10⁻⁷ on F1, F2 and F10 but only 69 on F3, 0.61 on F4 and 5.8 on F9; it is also weaker on F5 (81 versus 27 for GWO) and on the noisy F7. The likely reason is that the random-selection operator of HS fine-tunes a 30-dimensional separable vector more slowly than the leader-following moves of GWO and WOA, which exploit separability and a search-center bias; this explanation was not tested separately. On the Shekel functions the restart gives means of −10.2, −10.4 and −10.5, compared with −9.6 to −10.3 for GWO and −5.2 to −7.6 without restart. On the rotated functions SH-HS has the best mean on SR-Ellip, SR-Rastr and SR-Rosen, while IHS is better on SR-Ackley (0.023 versus 0.21).')
H2('5.3 Convergence and stability')
J('Figure 1 shows mean convergence curves. SH-HS converges much faster than HS, IHS, GHS and PSO on F1, F10 and F12, but GWO and WOA are faster on F1, F5, F9 and F10 in the first 30% of the budget; on multimodal problems the restart produces the visible step-wise improvements. To quantify convergence speed we ranked algorithms by the mean log-error over the 100 checkpoints of the convergence curve (area-under-curve rank): SH-HS 2.10, GWO 3.53, WOA 3.77, IHS 4.23, PSO 4.37, GHS 4.90, HS 5.10 (descriptive; no significance test was applied to this ranking). SH-HS therefore has the best overall convergence profile, although GWO and WOA are faster on the unimodal functions. For stability, the standard deviation of SH-HS is lower than that of HS on 26 of 30 problems, GHS on 25, PSO on 24, IHS on 21, WOA on 19 and GWO on 17. Boxplots are shown in Figure 2.')
d.add_picture('conv.png',width=Inches(6.5));CAP('Figure 1. Mean convergence curves (30 runs) on F1, F5, F9, F12, F23, two engineering problems and SR-Rastr. Log scale except F23.')
d.add_picture('box.png',width=Inches(6.5));CAP('Figure 2. Boxplots of final results (30 runs).')
H2('5.4 Ablation study')
J(f'Six variants were created by removing one component: A1 without success-history adaptation (IHS-like HMCR/PAR schedule), A2 without spread-based bandwidth (exponential time-decay bandwidth instead), A3 without best-guided pitch adjustment, A4 without Lévy jumps, A5 without restart and A6 without the final refinement phase. Table 5 shows that every removal worsens the mean rank, and removing the spread-based bandwidth (rank {ma["A2:no-spread"]:.2f} versus {ma["SH-HS"]:.2f} for the full method), success-history adaptation ({ma["A1:no-adapt"]:.2f}) or the restart ({ma["A5:no-restart"]:.2f}) is most harmful. The Friedman test over the seven variants is, however, not significant (χ² = {O["abl"]["chi"]:.2f}, p = {O["abl"]["p"]:.2f}), so the ablation ranking is indicative rather than conclusive. Pairwise Wilcoxon tests are clearer: the full method is significantly better than A1 on 13 problems, A2 on 18, A3 on 11, A4 on 9, A5 on 8 and A6 on 7 (mainly F3, F8, F15, F20, F23 and the rotated ellipsoid and Rastrigin), and significantly worse than the variants on 2–5 problems each (for example F2 and F4 against A6). The refinement phase has the smallest effect on the rank (about 0.1), so it is a minor component that could be removed if simplicity is preferred.')
CAP('Table 5. Ablation study: Friedman mean ranks over 30 problems and Wilcoxon W/T/L of the full SH-HS')
TB([['Variant','Mean rank','Full SH-HS W/T/L']]+[['SH-HS (full)',f'{ma["SH-HS"]:.2f}','—']]+[[a,f'{ma[a]:.2f}',f'{O["wl"][a][0]}/{O["wl"][a][1]}/{O["wl"][a][2]}'] for a in ['A1:no-adapt','A2:no-spread','A3:no-gbest','A4:no-levy','A5:no-restart','A6:no-refine']],fs=9)
H2('5.5 Constrained engineering problems')
J('Table 6 reports the best, mean and worst penalized objective values. SH-HS beats HS, IHS and GHS on mean value on all three problems (for example 6.11×10³ versus 6.78–8.02×10³ on the pressure vessel). PSO and GWO are better on the welded beam (means 1.72 and 1.73 versus 2.06), GWO is slightly better on the pressure vessel (6.07×10³ versus 6.11×10³), and the three methods are practically equal on the spring (0.0128–0.0129). WOA is unreliable on all three problems because of occasional runs trapped in infeasible regions. For the pressure vessel the continuous best-known value is about 5885.33; best values slightly below it (PSO, GWO) are due to marginal constraint violation allowed by the penalty method, not to real improvements. SH-HS reaches the best-known spring (0.012665) and welded-beam (1.724852) values in its best run but not consistently.')
rows=[['Problem','Statistic']+main]
for f in (101,102,103):
    for lab,fn in (('Best',np.min),('Mean',np.mean),('Worst',np.max)):
        rows.append([name(f) if lab=='Best' else '',lab]+[fmt(fn(M(f,a))) for a in main])
CAP('Table 6. Engineering problems (30 runs)')
TB(rows,fs=7.5)
H2('5.6 Complexity and run time')
J('The mean wall-clock time per run (Table 4) is of the same order for all algorithms, 0.01–0.07 s for 30,000 evaluations on cheap functions. SH-HS is the slowest (0.065 s versus 0.053 s for HS and 0.029 s for IHS and GHS), because of the per-improvisation parameter sampling and the spread computation. Times were measured with compiled code and mostly reflect the cost of the objective function, so they are indicative only.')
H2('5.7 Research hypotheses')
J('H1 (convergence speed): supported descriptively, SH-HS has the best area-under-curve rank (2.10), although GWO and WOA are faster on separable unimodal functions. H2 (accuracy): SH-HS has the best mean rank (2.23), significantly better than HS, GHS, WOA and IHS by the Nemenyi test, but the difference to GWO and PSO is within the critical difference; pairwise Wilcoxon tests show 17 wins and 11 losses against GWO. H3 (stability): supported against the HS family, PSO and WOA (lower standard deviation on 19–26 of 30 problems); weakly against GWO (17 of 30).')
H2('5.8 Limitations')
J('(i) The study uses a limited budget (30,000 FEs), so the ranking might change with larger budgets, where GWO/WOA would converge further on unimodal problems and HS variants might improve on multimodal ones. (ii) Competitors use default settings and were not tuned. (iii) SH-HS parameters (c, p_L, clipping ranges) were set once and no sensitivity analysis is reported. (iv) Only 23 classical functions and three engineering problems were used; CEC test suites with shifted and rotated functions would be a stronger test, because several classical functions have their optimum at the center of the search space, which favors some algorithms. (v) The components of SH-HS are adapted from earlier work, so the novelty is the integration, the parameter-memory reset at restart and the ablation evidence rather than a new principle; the novelty claim rests on a non-exhaustive literature search and must be re-checked before submission. (vi) The restart and refinement settings were chosen after preliminary runs that included benchmark functions F1–F23 (Section 4), which may slightly favor SH-HS; only the four shifted/rotated functions are held-out instances. The ablation test over seven variants is not significant at 0.05.')
# ---------- 6
H('6. Conclusion')
J('SH-HS adapts HMCR, PAR and a bandwidth scale from successful improvisations and ties the bandwidth to the spread of the harmony memory. On 23 benchmark functions and three engineering problems it clearly improves on HS, IHS and GHS and obtains the best mean rank (2.23), significantly better than the HS variants and WOA by the Nemenyi test and statistically comparable with GWO and PSO. The ranking advantage over GWO and PSO is not statistically significant, and SH-HS is clearly weaker than GWO and WOA on high-dimensional unimodal functions. Future work will test SH-HS on CEC 2017/2022 suites, improve fine convergence in high dimensions (for example with a local search stage), evaluate binary and multi-objective versions, and analyse parameter sensitivity.')
H('Declarations')
J('Data and code availability: the Python/Numba source code, all raw results and the supplementary table (best, worst, median, p-values) are provided with this submission and should be deposited in a public repository (e.g. GitHub with a Zenodo DOI) before submission. Competing interests: [to be completed by the authors]. Funding: [to be completed]. AI assistance: the implementation and experiments were generated with AI assistance and must be reviewed and reproduced by the authors before submission.')
H('References')
REF=['S. Geem, J. H. Kim, G. V. Loganathan, “A new heuristic optimization algorithm: harmony search,” Simulation, vol. 76, no. 2, pp. 60–68, 2001.',
'K. S. Lee, Z. W. Geem, “A new meta-heuristic algorithm for continuous engineering optimization: harmony search theory and practice,” Comput. Methods Appl. Mech. Eng., vol. 194, no. 36–38, pp. 3902–3933, 2005.',
'D. Manjarres et al., “A survey on applications of the harmony search algorithm,” Eng. Appl. Artif. Intell., vol. 26, no. 8, pp. 1818–1831, 2013.',
'M. Mahdavi, M. Fesanghary, E. Damangir, “An improved harmony search algorithm for solving optimization problems,” Appl. Math. Comput., vol. 188, no. 2, pp. 1567–1579, 2007.',
'M. G. H. Omran, M. Mahdavi, “Global-best harmony search,” Appl. Math. Comput., vol. 198, no. 2, pp. 643–656, 2008.',
'Q.-K. Pan, P. N. Suganthan, M. F. Tasgetiren, J. J. Liang, “A self-adaptive global best harmony search algorithm for continuous optimization problems,” Appl. Math. Comput., vol. 216, no. 3, pp. 830–848, 2010.',
'C.-M. Wang, Y.-F. Huang, “Self-adaptive harmony search algorithm for optimization,” Expert Syst. Appl., vol. 37, no. 4, pp. 2826–2837, 2010.',
'S. Das, A. Mukhopadhyay, A. Roy, A. Abraham, B. K. Panigrahi, “Exploratory power of the harmony search algorithm: analysis and improvements for global numerical optimization,” IEEE Trans. Syst. Man Cybern. B, vol. 41, no. 1, pp. 89–106, 2011.',
'M. Fesanghary, M. Mahdavi, M. Minary-Jolandan, Y. Alizadeh, “Hybridizing harmony search algorithm with sequential quadratic programming for engineering optimization problems,” Comput. Methods Appl. Mech. Eng., vol. 197, no. 33–40, pp. 3080–3091, 2008.',
'D. H. Wolpert, W. G. Macready, “No free lunch theorems for optimization,” IEEE Trans. Evol. Comput., vol. 1, no. 1, pp. 67–82, 1997.',
'K. Sörensen, “Metaheuristics—the metaphor exposed,” Int. Trans. Oper. Res., vol. 22, no. 1, pp. 3–18, 2015.',
'M. Črepinšek, S.-H. Liu, M. Mernik, “Exploration and exploitation in evolutionary algorithms: a survey,” ACM Comput. Surv., vol. 45, no. 3, art. 35, 2013.',
'J. Kennedy, R. Eberhart, “Particle swarm optimization,” in Proc. IEEE Int. Conf. Neural Networks, 1995, pp. 1942–1948.',
'Y. Shi, R. Eberhart, “A modified particle swarm optimizer,” in Proc. IEEE Int. Conf. Evol. Comput., 1998, pp. 69–73.',
'S. Mirjalili, S. M. Mirjalili, A. Lewis, “Grey wolf optimizer,” Adv. Eng. Softw., vol. 69, pp. 46–61, 2014.',
'S. Mirjalili, A. Lewis, “The whale optimization algorithm,” Adv. Eng. Softw., vol. 95, pp. 51–67, 2016.',
'R. Tanabe, A. Fukunaga, “Success-history based parameter adaptation for differential evolution,” in Proc. IEEE Congr. Evol. Comput., 2013, pp. 71–78.',
'J. Zhang, A. C. Sanderson, “JADE: adaptive differential evolution with optional external archive,” IEEE Trans. Evol. Comput., vol. 13, no. 5, pp. 945–958, 2009.',
'R. N. Mantegna, “Fast, accurate algorithm for numerical simulation of Lévy stable stochastic processes,” Phys. Rev. E, vol. 49, no. 5, pp. 4677–4683, 1994.',
'X. Yao, Y. Liu, G. Lin, “Evolutionary programming made faster,” IEEE Trans. Evol. Comput., vol. 3, no. 2, pp. 82–102, 1999.',
'C. A. Coello Coello, “Theoretical and numerical constraint-handling techniques used with evolutionary algorithms: a survey of the state of the art,” Comput. Methods Appl. Mech. Eng., vol. 191, no. 11–12, pp. 1245–1287, 2002.',
'J. Derrac, S. García, D. Molina, F. Herrera, “A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms,” Swarm Evol. Comput., vol. 1, no. 1, pp. 3–18, 2011.',
'J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” J. Mach. Learn. Res., vol. 7, pp. 1–30, 2006.',
'F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.',
'M. Friedman, “The use of ranks to avoid the assumption of normality implicit in the analysis of variance,” J. Am. Stat. Assoc., vol. 32, no. 200, pp. 675–701, 1937.',
'J. S. Arora, Introduction to Optimum Design. New York: McGraw-Hill, 1989.',
'E. Sandgren, “Nonlinear integer and discrete programming in mechanical design optimization,” J. Mech. Des., vol. 112, no. 2, pp. 223–229, 1990.',
'K. M. Ragsdell, D. T. Phillips, “Optimal design of a class of welded structures using geometric programming,” J. Eng. Ind., vol. 98, no. 3, pp. 1021–1025, 1976.',
'A. Ratnaweera, S. K. Halgamuge, H. C. Watson, “Self-organizing hierarchical particle swarm optimizer with time-varying acceleration coefficients,” IEEE Trans. Evol. Comput., vol. 8, no. 3, pp. 240–255, 2004.',
'X.-S. Yang, “Harmony search as a metaheuristic algorithm,” in Music-Inspired Harmony Search Algorithm, Z. W. Geem, Ed. Berlin: Springer, 2009, pp. 1–14.',
'Z. W. Geem, Ed., Music-Inspired Harmony Search Algorithm: Theory and Applications. Berlin: Springer, 2009.',
'[Authors to be completed], “A new differential mutation based adaptive harmony search algorithm for global optimization,” Appl. Sci., vol. 10, no. 8, art. 2916, 2020.',
'Z. W. Geem, K.-B. Sim, “Parameter-setting-free harmony search algorithm,” Appl. Math. Comput., vol. 217, no. 8, pp. 3881–3889, 2010.']
for i,r in enumerate(REF,1):
    p=P(f'[{i}] {r}',sz=9.5,sp=2)
d.save('HS_Q4_paper.docx')
print(CD,mr['GHS']-mr['SH-HS'],mr['IHS']-mr['SH-HS'],len(REF))

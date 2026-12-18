# 論文寫作框架與分工大綱 (Paper Blueprint & Writing Guide)
**Target Journals:** PRD / JHEP  
**Tentative Title:** *Probing Polarized Same-Sign $W^\pm W^\pm$ Scattering at the LHC with Particle Transformers*  
**Authors:** Cheng-Wei Chiang, Feng-Yang Hsieh, Chieh-An Yu  
**TeX Skeleton:** `Note/same_sign_ww_wrap/paper_framework.tex` (已編譯為 `paper_framework.pdf`)  

---

## 核心主軸與兩大主要賣點 (Core Narrative & Key Selling Points)

1. **賣點一：Particle Transformer (ParT) 粒子雲架構對雙重物理表徵困境的突破 (Representation Advantage)**
   * *電弱訊號隔離*：由色彩流 (Color-Flow) 軟強子拓撲主導，手刻變數 (Dense-NN) 缺乏全域色彩流感知。
   * *極化狀態分離*：極化態多重度完全重合，由精細衰變角主導，2D 卷積 (EventCNN) 的像素化網格模糊了角分辨率。
   * *ParT 的解方*：未壓縮探測器成分 + 粒子間連續幾何偏置 ($U_{ij}$)，兼具全域軟輻射感知與連續角幾何。
2. **賣點二：Unified Multi-Task 框架在訓練與推斷上的優雅性 (Workflow & Inference Advantage)**
   * 解決傳統兩步法需訓練 15 次大模型與決策割裂的缺點；
   * 單一共享主幹 + 帶遮罩聯合損失函數 (Masked Joint Loss)，**節省 67% 訓練算力**；
   * 共享特徵互惠（無負遷移，AUC 反超 Two-Step），並天然生成 $(O_{\mathrm{EW}}, O_{\mathrm{pol}})$ 關聯空間直接驅動 2D 剖析似然。
3. **物理結果的正確呈現角度**：
   * 不強調絕對的 $5\sigma$ 發現門檻；
   * 強調相對增益與**等效積分亮度增益 $+26\%\sim+31\%$** ($\mathcal{L}_{\mathrm{eff}} / \mathcal{L}_{\mathrm{nom}} = (Z / Z_0)^2$)；
   * 純縱向極化的 95% CL 上限壓低至 $\mu \le 1.169$（極度逼近標準模型 $\mu=1$）。

---

## 骨幹結構速查 (各章節僅保留標題與精簡列點)

* **Abstract**：精簡摘要（1 段，交代動機、ParT 與 Unified 兩大賣點、等效亮度增益 $+26\%\sim+31\%$ 與 $\mu \le 1.169$）。
* **Sec 1: Introduction and Physics Motivation**
  * 1.1 EWSB 理論動機與 Goldstone 等價定理（$W_{\mathrm{L}}W_{\mathrm{L}}$ 么正性，同號雙輕子為黃金通道）。
  * 1.2 實驗困難（雙微中子逃逸、極小純縱向截面、不可約 QCD $WWjj$ 與 $WZjj$ 背景）。
  * 1.3 雙重表徵困境（Dense-NN 缺少色彩流軟輻射；EventCNN 像素化模糊了極化角關聯）。
  * 1.4 本文兩大解方（ParT 粒子雲幾何注意力 + Unified 帶遮罩多任務框架）與章節組織。
* **Sec 2: Monte Carlo Simulation and Event Selection**
  * 2.1 訊號（LL, LT, TT 在 $WW$-cmf 定義）與背景過程（QCD $WWjj$, EW/QCD $WZjj$）。
  * 2.2 模擬工具鏈（MadGraph5 + Pythia8 + Delphes ATLAS card）。
  * 2.3 訊號區選取切步（含 Table 1: Cutflow 表，Table 2: 139 fb⁻¹ 產額表）。
* **Sec 3: Event Representations and Deep Learning Architectures**
  * 3.1 目標任務定義（Task 1: EW vs Bkg; Task 2: LL vs TX 與 LX vs TT）。
  * 3.2 三層表徵階梯：
    * Tier 1: Dense-NN（32 個高階特徵）。
    * Tier 2: EventCNN（$3 \times 40 \times 40$ 能量流圖像）。
    * Tier 3: Particle Transformer（128 個 EFlow 成分，成對幾何特徵 $U_{ij}$，P-MHA 幾何注意力偏置公式，Class token 聚合）。
  * 3.3 歸納偏置比較（ParT 兼備軟輻射感知與連續角幾何）。
* **Sec 4: The Unified Multi-Task Analysis Paradigm**
  * 4.1 傳統兩步法痛點（15 次獨立訓練、相空間割裂與步驟誤差累積）。
  * 4.2 Unified 架構與帶遮罩聯合損失函數（Masked Joint Loss 公式，指示函數 $\mathbb{I}_{(\text{is EW})}$，任務平衡 $\lambda=0.35$）。
  * 4.3 核心優勢（節省 67% 訓練算力，無負遷移，天然輸出 2D 關聯判別空間）。
* **Sec 5: Experimental Results, Microscopic Insights, and Statistical Sensitivity**
  * 5.1 訓練設定（5-Fold 交叉驗證、AdamW + 餘弦退火排程、早停耐心值 20）。
  * 5.2 分類基準（含 Table 3: Master AUC 表，Unified ParT 全面反超 Two-Step）。
  * 5.3 微觀物理機制（含 EFlow 多重度分佈圖，解釋色彩流軟輻射差異與極化角關聯）。
  * 5.4 2D 判別曲面（含 $(O_{\mathrm{EW}}, O_{\mathrm{pol}})$ 二維分佈圖）。
  * 5.5 pyhf 剖析似然與統計敏感度（含 Table 4: 靈敏度主表，凸顯 $+26\%\sim+31\%$ 等效亮度增益與 $\mu \le 1.169$）。
* **Sec 6: Discussions and Conclusions**
  * 6.1 架構突破總結。
  * 6.2 系統不確定度定性韌性探討（JES/JER 全事件幾何穩定性，$\mu_{\mathrm{T}}$ 未約束吸收理論尺度偏差）。
  * 6.3 HL-LHC (3000 fb⁻¹) 外推（純縱向預期超越 $3\sigma$）。

---

## 建議分工表 (Suggested Task Division)

| 章節 | 建議負責人 | 主要產出方向 |
| :--- | :--- | :--- |
| **Title & Abstract** | 謝豐仰 (FYH) / 江祥偉教授 (CWC) | 核心敘事敲定、精簡摘要修訂 |
| **Sec 1: Introduction** | 謝豐仰 (FYH) / 江祥偉教授 (CWC) | EWSB 動機、實驗困難、雙重表徵困境 |
| **Sec 2: MC Simulation & Selection** | 游捷安 (CAY) / 謝豐仰 (FYH) | 模擬工具、Cutflow 表與產額表校對 |
| **Sec 3: Representations & ParT** | 游捷安 (CAY) / 謝豐仰 (FYH) | 32f 特徵、ParT P-MHA 數學式、歸納偏置論述 |
| **Sec 4: Unified Paradigm** | 謝豐仰 (FYH) | 多任務架構、Masked Loss 公式、67% 算力節省 |
| **Sec 5: Results & pyhf Inference** | 謝豐仰 (FYH) | AUC 表、EFlow 微觀機制、pyhf 2D 擬合與亮度增益 |
| **Sec 6: Discussions & Conclusions** | 謝豐仰 (FYH) / 江祥偉教授 (CWC) | 系統誤差定性評估、HL-LHC 外推、結語定稿 |

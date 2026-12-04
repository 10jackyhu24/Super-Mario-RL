# 瑪利歐強化學習實驗 v1

本專案將期中報告的最小實驗做成可重跑的 Python 專案。四個代理各自在 World 1-1 至 1-4 收集經驗，輪流各執行一步，再按同一套時程更新 CNN。三種方法共用影像前處理、7 種操作、獎勵、訓練預算及評估流程。

## 安裝

使用 64 位元 Python 3.13。以下 PowerShell 範例從專案根目錄執行。若 `py` 未設定，第一行可用 Python 3.13 的 `python.exe` 完整路徑執行。

```powershell
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

這版使用 `gym-super-mario-bros 9.1.0` 的 Gymnasium API。Windows 的預設安裝可用 CPU，`--device auto` 會在目前 PyTorch 支援 CUDA 時使用 GPU。每個 run 會保存套件版本與實際裝置。[環境套件文件](https://pypi.org/project/gym-super-mario-bros/9.1.0/)

## 執行

用四個真實關卡跑一次短訓練，確認 replay、梯度更新、同步、checkpoint 與 CSV 皆能運作。

```powershell
& $python -m mario_rl train --config configs/smoke.json --method dqn --sync fixed --output runs/demo
& $python -m mario_rl evaluate runs/demo/checkpoint.pt --world 1-1 --episodes 3
```

正式設定的預算暫定為每關 100,000 次決策，四關合計 400,000 步。各關每累積 10,000 步評估一次。可在 `configs/baseline.json` 調整預算。

```powershell
# 四關 DQN 基線
& $python -m mario_rl train --method dqn --sync none --output runs/dqn-baseline

# 三種方法 × 兩種同步設定 × 三個 seeds，共 18 次實驗
& $python -m mario_rl matrix --output runs/matrix

# 同步頻率消融。閾值是四個代理累積待交換的 transition 數
& $python -m mario_rl matrix --sync none fixed threshold:4000 threshold:16000 --output runs/sync-study
```

`matrix` 預設 seeds 為 11、22、33，可用 `--methods`、`--sync`、`--seeds` 指定子集。`train`、`matrix` 都可用 `--steps-per-world` 改步數。請為每次執行指定新的輸出目錄，或省略 `--output` 讓程式產生目錄名。

## 即時圖表與遊戲畫面

每個新 run 在 CSV 增加資料時會用 Matplotlib 更新 `plots.png`，最多每兩秒更新一次，結束時會補上最後一批資料。圖表包含各關最近 20 回合的平均訓練回報和距離、評估指標，以及累計 replay 傳輸量。評估圖的空心點是目前已完成回合的暫時平均。

```powershell
# 新訓練，同時開啟圖表與 World 1-1 的彩色遊戲畫面
& $python -m mario_rl train --config configs/smoke.json --plot --render 1-1

# 用現有 CSV 產生 PNG 或開啟即時監看視窗
& $python -m mario_rl plot runs/dqn-baseline
& $python -m mario_rl plot runs/dqn-baseline --watch

# 用最近一次存檔觀看 World 1-3 的貪婪策略
& $python -m mario_rl evaluate runs/dqn-baseline/checkpoint.pt --world 1-3 --episodes 1 --render
```

`train --plot` 開啟即時圖表視窗。`train --render` 預覽設定中的第一關，也可指定關卡。預覽會顯示同一個 run 的訓練及評估畫面，畫面播放速度由訓練進度決定。關閉視窗後訓練與記錄會繼續。`plot --watch` 可在另一個終端跟著已啟動的訓練看圖，關閉圖表視窗即可結束監看。視窗需要桌面環境。

## 實驗設定

| 選項 | v1 實作 |
| --- | --- |
| DQN | ε-greedy，線性降低 ε，使用 replay 與 target network |
| PHE | 每個代理在 transition 進入自己的 replay 時抽取一次高斯獎勵擾動，更新時保留這筆擾動 |
| LMC | 在共同的 Adam 更新後加上與 `sqrt(2 × learning_rate)` 成比例的高斯參數擾動 |
| `none` | 每個代理從本地 replay 取樣 |
| `fixed` | 每隔指定的每關步數，交換上次同步以來新增的經驗 |
| `threshold` | 所有代理的待交換經驗總量達到指定閾值後同步 |

PHE 與 LMC 在共同的隨機暖身後用貪婪策略操作。這版以論文的 Mario 流程為基礎，採用單 CNN 的 PHE、Adam 加雜訊的 LMC，以及進程內 replay 交換。官方實驗使用不同的擾動細節與模型聚合，因此這版的結果應解讀為專題自己的消融基線。[研究論文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8839556afa4efe2a7dc5aae5e0a22fd4-Abstract-Conference.html) · [官方 Mario 實作](https://github.com/panxulab/MARL-CoopTS/blob/main/mario_main.py)

- 影像輸入為連續 4 張 84×84 灰階圖，每次決策最多重複 4 個環境影格。每個代理的 episode 以旗桿或斧頭通關、死亡或步數上限結束。步數上限在 TD 更新時保留 bootstrap。
- 獎勵由新進度、通關獎勵、死亡罰分和持續停滯罰分組成。CSV 同時保留環境原始回報。停滯比例是連續指定決策步數無新進度後，處於停滯狀態的步數占比。
- Normalized distance 以起點到最遠 x 的差除以起點到參考終點 x 的差。通關記為 1。x 座標在支線或換區時可能跳動，因此此值是進度近似。跨關比較優先看通關率。[各關參考座標](https://github.com/ppaquette/gym-super-mario/blob/master/ppaquette_gym_super_mario/lua/super-mario-bros.lua)
- 所有方法用固定的評估 seeds 和貪婪策略評估。`environment_steps` 是四關累計的訓練決策數，評估與起始的隨機等待不計入預算。平均完成時間以通關 episode 的決策步數計算。

## 輸出

| 檔案 | 內容 |
| --- | --- |
| `config.json`、`runtime.json` | 完整設定、實際裝置及套件版本 |
| `checkpoint.pt` | 最近一次評估時的模型，可供獨立評估 |
| `training.csv`、`evaluation.csv` | 各關卡每個已完成回合的紀錄 |
| `learning.csv` | 從第 0 步開始，按關卡與全關卡記錄通關率、距離、死亡率、停滯等指標 |
| `sync.csv` | 同步次數、經驗筆數、估計上下傳 bytes 及本機交換耗時 |
| `plots.png` | 依 CSV 更新的 Matplotlib 圖表 |
| `summary.json` | 達到通關率門檻所需的 steps 和 episodes、學習曲線 AUC、最差關卡 |
| 矩陣的 `runs.csv`、`summary.csv`、`world_summary.csv` | 各 run 結果及跨 seed 的平均、樣本標準差與有效樣本數 |

AUC 用總訓練步數正規化。門檻依固定評估時點判定，未達門檻會留空。交換 bytes 估算每筆觀測、動作、回報和終止旗標各自傳一次至邏輯伺服器，再傳給其他代理。
`learning.csv` 的每次同步平均變化量採用相鄰評估的指標差除以該區間的同步次數，適合搭配無同步對照組解讀。

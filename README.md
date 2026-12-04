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

## 逐條執行報告實驗

比較 DQN、PHE 和 LMC 可以直接使用專案的 `.venv`，**無須 Docker**。以下主實驗固定不共享 replay，使用 seeds 11、22、33，共 **9 組**。每組各自停訓，DQN、PHE、LMC 與各 seed 都有獨立資料夾。

### 1. 設定路徑和停訓規則

```powershell
Set-Location 'C:\D\Programming\AI\Super-Mario'
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$config = 'configs/baseline.json'
$device = 'cpu'
$study = 'runs/plateau-v1'
$trials = "$study/trials"
$plateauOptions = @('--until-plateau', '--plateau-patience', '5', '--plateau-min-distance-gain', '0.005')
```

每關累積 10,000 步會評估一次，每關評估 10 回合。先看四關合併的通關率。若通關率持平，標準化距離比上次最佳評估至少增加 **0.5 個百分點**也算進步。暖身後連續 **5 次評估**沒有達到改善標準就停訓。`--until-plateau` 採用此停訓規則，步數由各組自己的評估進展決定。每組使用相同評估 seeds。

### 2. 逐條跑完 9 組

```powershell
& $python -m mario_rl train --config $config --device $device @plateauOptions --method dqn --sync none --seed 11 --output "$trials/dqn/seed11"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method dqn --sync none --seed 22 --output "$trials/dqn/seed22"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method dqn --sync none --seed 33 --output "$trials/dqn/seed33"

& $python -m mario_rl train --config $config --device $device @plateauOptions --method phe --sync none --seed 11 --output "$trials/phe/seed11"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method phe --sync none --seed 22 --output "$trials/phe/seed22"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method phe --sync none --seed 33 --output "$trials/phe/seed33"

& $python -m mario_rl train --config $config --device $device @plateauOptions --method lmc --sync none --seed 11 --output "$trials/lmc/seed11"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method lmc --sync none --seed 22 --output "$trials/lmc/seed22"
& $python -m mario_rl train --config $config --device $device @plateauOptions --method lmc --sync none --seed 33 --output "$trials/lmc/seed33"
```

`summary.json` 出現且 `stop_reason` 為 `plateau` 時，該組已完成。`checkpoint.pt` 是停訓時的模型，`best_checkpoint.pt` 是停訓規則選出的最佳評估模型，兩者都可以用 `evaluate` 播放。若某組中途停止，先把未完成資料夾移到 `$trials` 外，再重跑同一行。

### 3. 產生報告表格和曲線

```powershell
if (@(Get-ChildItem -LiteralPath $trials -Recurse -File -Filter summary.json).Count -ne 9) { throw 'Expected 9 completed training runs.' }
& $python -m mario_rl summarize $trials --output "$study/report"
Import-Csv "$study/report/summary.csv" | Format-Table method,seeds,clear_rate_mean,death_rate_mean,mean_no_progress_ratio_mean,environment_steps_mean
Invoke-Item "$study/report/learning_curves.png"
```

- `runs.csv` 列出個別 seed 停訓當次的評估、實際步數和停訓原因。
- `summary.csv`、`world_summary.csv` 列出整體與各關卡指標的跨 seed 平均及標準差。可使用 `clear_rate_std`、`death_rate_std` 和 `mean_no_progress_ratio_std` 比較不同 seeds 的差異。
- `learning_curves.png` 的每條平均曲線畫到該條件所有 seeds 都有資料的最後一個評估點。完整的逐步統計和各點有效 seed 數在 `learning_summary.csv`。
- `no_progress_ratio` 是回合內沒有取得新進度的決策步占比。`stall_ratio` 計算連續多步無進展後的停滯占比。舊 run 的逐步無進展比例欄位在彙整中留空。
- 各組停訓步數可能不同。報告終點表時並列實際步數；比較在相同步數的樣本效率時，可看曲線的共同步數，或使用下方的固定預算實驗。

### 選做同步對照與固定預算比較

若需完成投影片的同步對照，可在同一停訓規則下再跑 9 組固定同步，與上面的 9 組合併彙整。這個指令會逐組執行，仍會為每組建立獨立資料夾。

```powershell
& $python -m mario_rl matrix --config $config --device $device @plateauOptions --sync fixed --output "$trials/fixed"
& $python -m mario_rl summarize $trials --output "$study/report-with-sharing"
```

若要按相同預算比較探索策略與同步成本，可將固定步數實驗保存在另一個目錄。預設每組每關 100,000 步，四關共 400,000 步。LMC 的 4,000 和 16,000 筆經驗門檻分別相當於每關約 1,000 和 4,000 步同步一次。

```powershell
& $python -m mario_rl matrix --config $config --device $device --sync none fixed --output runs/fixed-budget-v1/main
& $python -m mario_rl matrix --config $config --device $device --methods lmc --sync threshold:4000 threshold:16000 --output runs/fixed-budget-v1/thresholds
& $python -m mario_rl summarize runs/fixed-budget-v1 --output runs/fixed-budget-report
```

### 選做官方 DQN 重現

開啟 Docker Desktop 並使用 Linux 容器。官方程式依預設使用 seed 20，四關各跑 30 輪、每輪 200 個 episode，再由本專案的啟動腳本儲存最後的全域網路與四關評估。容器固定舊版 Gym、Python 3.10 與官方原始碼版本。[官方 Mario 程式](https://github.com/panxulab/MARL-CoopTS/blob/737c6028baad14cc0275b6b49664ce14e166658d/mario_main.py) · [PyTorch 舊版套件](https://pytorch.org/get-started/previous-versions/)

```powershell
docker info --format '{{.OSType}}'
docker build --platform linux/amd64 --tag mario-coopts-official ./official
New-Item -ItemType Directory -Path "$study/official"
$officialResults = (Resolve-Path "$study/official").Path
docker run --rm --platform linux/amd64 --mount "type=bind,source=$officialResults,target=/results" mario-coopts-official
```

成果在 `$study/official`，包含訓練回報 `dqn_agent3_20.csv`、`official_evaluation.csv` 和 `Mario/global/` 模型。由於官方使用 episode 預算及模型聚合，報告單獨列出這組的重現結果。自己的三種方法比較可以直接使用上面的 Windows 指令。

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
| `best_checkpoint.pt` | 停訓模式中，依通關率和距離選出的最佳模型 |
| `training.csv`、`evaluation.csv` | 各關卡每個已完成回合的紀錄 |
| `learning.csv` | 從第 0 步開始，按關卡與全關卡記錄通關率、距離、死亡率、停滯等指標 |
| `sync.csv` | 同步次數、經驗筆數、估計上下傳 bytes 及本機交換耗時 |
| `plots.png` | 依 CSV 更新的 Matplotlib 圖表 |
| `summary.json` | 達到通關率門檻所需的 steps 和 episodes、學習曲線 AUC、最差關卡 |
| 矩陣的 `runs.csv`、`summary.csv`、`world_summary.csv` | 各 run 結果及跨 seed 的平均、樣本標準差與有效樣本數 |

AUC 用總訓練步數正規化。門檻依固定評估時點判定，未達門檻會留空。交換 bytes 估算每筆觀測、動作、回報和終止旗標各自傳一次至邏輯伺服器，再傳給其他代理。
`learning.csv` 的每次同步平均變化量採用相鄰評估的指標差除以該區間的同步次數，適合搭配無同步對照組解讀。

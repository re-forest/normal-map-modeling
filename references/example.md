# 從一張合成圖走完判讀與複查

在技能根目錄執行。使用可寫的空白工作區時，把 `scripts/` 改為技能中腳本資料夾的路徑。所有輸出均由公式生成，無需下載素材。重跑請選新位置。

```sh
python scripts/demo.py --out sample
python scripts/signals.py --normal sample/normal.png --mask sample/mask.png --green up --section 8 48 152 48 --out readings
python scripts/trace.py --signals readings --seed 80 48 --out lines
python scripts/integrate.py --normal sample/normal.png --mask sample/mask.png --green up --row 48 --out relief
python scripts/review.py --reference sample/normal.png --geometry sample/geometry.png --shading sample/shading.png --ref-mask sample/mask.png --model-mask sample/model.png --green up --region 102 28 28 40 --pick 115 48 --out comparison
```

## 驗算

1. 原始圖為 161 × 97，前景是 x=6–154、y=6–90，共 12,665 點。以 y=48 的橫剖檢查 `readings/signals.json`，先看 `orientation` 和 `sections`。未傳入深度，深度票數應為零。另跑下列命令可查相同法線搭配同源深度的效果。深度由已知曲面生成，僅用於驗算。
2. `lines/lines.jsonl` 應有 6 條。左側 x=29.5、39.5、49.5 是凹、凸、凹，右側 x=106.5、115.5、124.5 是凸、凹、凸。兩外側的變向是中心稜或槽回到基面的位置。不可把這六條都當分件線。
3. `relief/profiles.csv` 中左凸右凹。`sample/truth.npy` 給出理想高度，先在有效區扣除均值再比較 `relief/surface.npz` 的 `height`。同為單位像距，考慮 8 位元向量的量化誤差。此例誤差約 0.004 個高度單位（均方根），只用來確認數值方向與尺度。
4. 看 `comparison/overview.png` 的右上橘區與右側原圖獨有的槽壁。`stats.json` 應記錄 247 個僅參考圖可見的像素。查 (115,48) 時，兩種模型法線都漏掉槽，彼此卻非常接近。左稜幾何仍在，平滑法線已把它削弱。先查右槽的幾何和左稜的平滑範圍。實際模型還需要核對首命中面、灰模和材質。

```sh
python scripts/signals.py --normal sample/normal.png --mask sample/mask.png --depth sample/depth.png --near bright --green up --section 8 48 152 48 --out depth-check
python scripts/layers.py --signals depth-check --depth sample/depth.png --out layers
```

也可把第一段的 `review.py` 另加 `--edge-deg 7` 並換一個新輸出位置。比較左稜可看到平滑折線由橘轉白，但第 48 列中心的原圖轉角仍約 +66.26°，平滑只有 +18.55°。顏色改變反映門檻與位置，不能證明幅度已吻合。

反例可用同一組資料把綠軸改成 `down` 另存一次。讀取兩版的旋度與深度方向提示，不要只看水平稜線的位置是否相同。若兩版皆無明確提示，改查已知斜面的方向。

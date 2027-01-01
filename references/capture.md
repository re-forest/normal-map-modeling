# Blender 正交取樣與面號追查

僅在需要匯出已授權場景的幾何資料時使用。已有同機位法線即可直接[比對](review.md)。腳本使用 Blender 內建 Python 與 NumPy，不依賴外掛，不建立面屬性，不儲存場景。請先核對來源和外部依賴，在可信的副本上操作。

```sh
blender --background --factory-startup --disable-autoexec candidate.blend --python-exit-code 1 --python scripts/capture.py -- --out capture
python scripts/review.py --reference ref.png --ref-mask ref_mask.png --geometry capture/geometry.png --shading capture/shading.png --model-mask capture/mask.png --green up --face-ids capture/ids.npy --pick 40 30 --out check
```

使用實際 Blender 執行檔，腳本路徑相對於啟動目錄。此命令以保存的畫格、場景與作用中正交相機取樣，解析度百分比需為 100，關閉裁切與多視圖。`--disable-autoexec` 會停用依賴自動執行的腳本，若姿勢或可見性因此不同，停止比較。範例假設原圖也採綠向上，兩邊不同時先把向下那份的綠通道轉為 `255 − G` 並保存轉換紀錄。

## 判讀限制

- 以目前視圖層在依賴圖可取得的求值網格為準，略過隱藏渲染的物件，將其餘網格當不透明表面。先確認視窗、渲染的物件集合及細分層級一致。材質透明、裁切髮卡、隱藏集合、渲染專用修改器、程序實例、曲線、體積、粒子、材質置換與凹凸都可能產生差異。工具遇未支援的可見非網格表面或網格實例會停止。需要時另用已核對的網格副本或渲染器的資料通道，與實際分件色圖驗證。
- 每像素中心一條射線，無反鋸齒。涵蓋前後遮擋物的三角形共用同一相機座標，取裁切範圍內最近命中。共面重疊、極薄與邊緣處可能有歧義。單獨顯示部件只用來解釋被遮去的範圍。量大時先估算記憶體和時間，腳本會將求值網格的三角形放在記憶體中。
- `geometry.png` 是三角形幾何面方向，`shading.png` 由相同三角形的面角法線重心插值並正規化。皆為相機空間、綠向上、無材質凹凸。`mask.png` 白色表示命中。`camera_z.npy` 為相機 Z，鏡頭前是負值，愈大愈近，未命中為 NaN。`capture.json` 保存機位變換、畫幅左上角、像距、版本、畫格與命中數，可由 `(left+(x+0.5)sx, top−(y+0.5)sy, z)` 還原相機點，再逆變換至世界。
- `ids.npy` 的 `[y,x]` 為這次取樣的全域面編號，0 是背景。`faces.csv` 連至物件名稱（JSON 字串）和求值後 polygon 編號。**每次求值、換版或拓樸改變都要重查**。若所有網格本來就有整數面屬性，可在 `--out capture` 後加 `--attribute PartFaceID` 記錄屬性值。先核對屬性在修改器前後的繼承、重號和生成面，再回選基礎控制面。沒有這個屬性仍能輸出，但不可把求值面號當原始面號。
- 分件圖可用來核對同一部件，面號與命中位置可用來核對同一表面。原畫沒有面號時仍需人工比對遮擋交點與造型特徵。傳入不同來源的 `--same-layer` 前，先確認它遮住所有不確定點。

# Aggiornamento lavori — Ruolo A (Federico)

**Data:** 3 dicembre 2026  
**Branch:** `a/A1-colab-environment` (derivato da `setup/roadmap`)  
**Stato generale:** ambiente Colab su Tesla T4 predisposto; estensioni CUDA compilate e verificate; percorsi centralizzati verificati con test automatici. La prima esecuzione end-to-end con i dati MAD-Sim non è ancora avviata.

## 1. Attività completate da Federico

### Ambiente Colab e CUDA

- Configurato il runtime Google Colab con GPU NVIDIA Tesla T4.
- Verificate le versioni del runtime: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0.
- Verificata la disponibilità di CUDA e la capability 7.5 della T4.
- Compilata `diff-gaussian-rasterization`. Per risolvere l'errore di compilazione relativo a `std::uintptr_t`, `uint32_t` e `uint64_t`, è stato necessario aggiungere l'include `<cstdint>` e le dichiarazioni dei tipi a dimensione fissa in `rasterizer_impl.h`.
- Compilata anche `simple-knn`.
- Superato lo smoke test CUDA: import del rasterizer e chiamata dell'operazione `distCUDA2` su tensori CUDA.
- Eseguita la cella 5 aggiornata del notebook il 3 dicembre 2026: `TORCH_CUDA_ARCH_LIST = 7.5`, `PyTorch CUDA = 13.0` e `Compilazione terminata.`.
- Superata la verifica finale: GPU `Tesla T4`, CUDA `13.0`, import di `diff_gaussian_rasterization` e `simple_knn._C` riusciti, operazione `simple_knn_cuda.distCUDA2` su tensore CUDA completata con shape `(32,)`.

**Esito:** setup CUDA di base verificato nel runtime Colab personale di Federico. Questo non certifica ancora il setup sui runtime degli altri collaboratori, che dovranno eseguire autonomamente le celle di setup.

### Notebook, Drive condiviso e percorsi

- Preparato il notebook `00_setup_colab_splatpose.ipynb` per diagnostica, clone del branch, collegamento a Drive, installazione delle sole dipendenze mancanti, compilazione e verifica delle estensioni.
- Collegato il Drive condiviso e impostato `SPLATPOSE_ROOT=/content/drive/MyDrive/SplatPose_shared`.
- Verificato che `common.paths.root()` restituisca la root condivisa e che le classi configurate siano `02Unicorn`, `03Mallard`, `07Owl`, `16Cat`.
- Esteso `common/paths.py` con funzioni centralizzate per `data/`, `MAD-Sim_3dgs/`, `MAD-Sim_Subsets/` e `data/loftr/indoor_ds_new.ckpt`, mantenendo `mad_dir()` per il dataset originale.
- Verificato in Colab che Python carichi il modulo corretto da `/content/SplatPose/common/paths.py` e che le quattro funzioni restituiscano i percorsi attesi sotto `SPLATPOSE_ROOT`.
- **Eseguito il 3 dicembre 2026 `python -m pytest tests/test_common.py -q`: 18 passed in 6.98s.** I test del modulo `common.paths` sono quindi superati.
- Generato uno snapshot dell'ambiente (`colab_runtime_freeze.txt` e `colab_runtime.json`) nella cartella locale `/content/SplatPose/envs/`. Lo snapshot non è ancora stato copiato nel Drive condiviso.

**Nota:** la verifica dei percorsi e i test non dimostrano che dataset e checkpoint esistano già sul Drive; la loro presenza e integrità devono ancora essere controllate.

### Istruzioni per il team: come usare il notebook Colab condiviso

Il notebook è un documento condiviso, ma **ogni persona avvia il proprio runtime Colab**. Non si condivide la stessa GPU, RAM o sessione Python.

1. Aprire la cartella `SplatPose_shared` condivisa su Google Drive e aprire `00_setup_colab_splatpose.ipynb` con Google Colab.
2. Se la cartella condivisa non compare sotto `Il mio Drive`, aggiungerla come collegamento a `Il mio Drive`; in alternativa, usare nel notebook il percorso effettivo con cui è montata.
3. In Colab, scegliere un runtime con GPU (Runtime → Cambia tipo di runtime → GPU) e premere **Connetti**.
4. Eseguire le celle del notebook dall'alto verso il basso, seguendo le istruzioni. Ciascuno deve autorizzare il montaggio del proprio Drive: questo dà accesso alla cartella condivisa, non crea una seconda copia dei dati.
5. La cella 5 compila le estensioni CUDA nel runtime personale. Anche se Federico l'ha già eseguita, Marco, Sebastiano e Gabriele devono eseguirla nei rispettivi runtime: le librerie compilate nella sessione di Federico non vengono trasferite nelle loro sessioni.
6. Dopo un reset o una nuova sessione Colab, le dipendenze e le estensioni presenti solo nel runtime potrebbero dover essere reinstallate/ricompilate; seguire nuovamente le celle di setup.
7. Salvare dataset, checkpoint e risultati nella cartella Drive condivisa secondo il contratto dati. Evitare di sovrascrivere o cancellare gli artefatti degli altri; concordare nomi distinti per run ed esperimenti.

Il notebook condiviso può essere modificato da tutti gli utenti con permesso Editor: coordinare le modifiche alle celle comuni. Il codice sorgente resta versionato su GitHub; Drive è l'archivio condiviso per dati e artefatti di grandi dimensioni.



### Verifica degli artefatti condivisi — 3 dicembre 2026

Eseguito in Colab un controllo in sola lettura delle directory `splats/`, `runs/`, `synthetic/` e `detector/`.

- Tutte e quattro le directory esistono, ma risultano vuote.
- Non sono quindi disponibili splat, run, dataset sintetici o artefatti detector già prodotti nel Drive condiviso.

**Esito:** al momento non risultano artefatti di esperimenti precedenti recuperabili da queste directory. La produzione degli artefatti dipende dall'arrivo dei dati e dall'avvio della pipeline.

### Verifica del branch aggiornato in Colab — 3 dicembre 2026

Per non sovrascrivere il runtime precedente, è stato clonato il repository del progetto in `/content/SplatPose-A1`, sul branch `a/A1-colab-environment`. Il precedente clone `/content/SplatPose` è stato lasciato intatto: contiene 7 commit locali non pubblicati, modifiche locali ai submodule CUDA e gli snapshot `envs/colab_runtime.json` e `envs/colab_runtime_freeze.txt`.

Sul clone aggiornato:
- `python -m compileall -q train_and_render.py train_and_pose_est.py pose_estimation.py utils_pose_est.py common`: completato senza errori.
- `python -m pytest -q`: **18 passed in 7.69s**.
- Il controllo dei percorsi tramite `common.paths` ha confermato che MAD-Sim originale, MAD-Sim_3dgs, MAD-Sim_Subsets e checkpoint LoFTR non esistono attualmente nei percorsi attesi sul Drive condiviso.

**Esito:** verifiche statiche e test automatici superati sul branch aggiornato. La pipeline end-to-end resta bloccata dalla mancanza dei dati e del checkpoint. La compilazione CUDA era stata verificata nel runtime precedente `/content/SplatPose`; non è ancora stata ripetuta nel nuovo clone `/content/SplatPose-A1`.

### Verifica effettiva del Drive condiviso — 3 dicembre 2026

Eseguito in Colab un controllo in sola lettura della struttura sotto `SPLATPOSE_ROOT`.

- Presente: `data/`.
- Assenti: `data/MAD-Sim/`, `data/MAD-Sim_3dgs/`, `data/MAD-Sim_Subsets/` e `data/loftr/`.
- Assente il checkpoint `data/loftr/indoor_ds_new.ckpt`.
- Presenti le cartelle principali `splats/`, `runs/`, `synthetic/` e `detector/`.
- Ispezionati i percorsi previsti per i tre dataset: nessuna delle tre cartelle dataset è attualmente presente.

**Esito:** i percorsi sono corretti, ma i dati richiesti non sono ancora stati caricati nel Drive condiviso. Non avviare training o pose estimation su dati reali finché MAD-Sim e il checkpoint richiesto non saranno disponibili. La disponibilità di `MAD-Sim_3dgs` e `MAD-Sim_Subsets` va verificata dopo il caricamento/preparazione da parte di Marco.

### Verifica strutturale dei dataset e dei subset — 3 dicembre 2026

Verificato in Colab il contenuto del Drive condiviso.

- `MAD-Sim`: 14.760 file, circa 0,992 GB; per le quattro classi del progetto sono presenti `train/good`, `test/`, `ground_truth/` e `transforms.json`.
- `MAD-Sim_3dgs`: 888 file, circa 0,115 GB; tutte le quattro classi contengono `train/`, `test/`, `transforms_train.json` e `transforms_test.json`.
- `MAD-Sim_Subsets`: 6.288 file, circa 0,486 GB; presenti `0.2_0` e `0.5_0`, ciascuno con `pose/` e `ano/` per tutte le quattro classi. Nel ramo `pose/<classe>/` sono presenti `train/`, `test/`, `transforms_train.json`, `transforms_test.json`; nel ramo `ano/<classe>/` sono presenti `ground_truth/`, `test/`, `train/`, `transforms.json`.
- `data/loftr/indoor_ds_new.ckpt`: presente, circa 0,043 GB.
- `data/test_index/`: presenti i quattro CSV di classe.

**Discrepanza da risolvere prima della pose estimation:** il codice del branch usa `MAD-Sim_Subsets/0.8_0/pose` e `evaluate_pose_estimation` usa `0.8_0`. La versione corrente di `prepare_subset_lego_ad.py` imposta `splits_to_train = [0.8]` e `n_runs = 1`; il parametro è la frazione di immagini originali `train/good` selezionate per il training, mentre il resto va nel test. Il Drive contiene invece solo `0.2_0` e `0.5_0`, non `0.8_0`.

Non sostituire automaticamente `0.8_0` con `0.5_0`: prima chiedere a Marco se `0.8_0` è ancora in preparazione o se il gruppo ha deciso un diverso split sperimentale. Non rigenerare il subset senza coordinamento, perché lo script effettua una selezione casuale e la riproducibilità dello split va concordata.

### Ispezione diretta della root Drive condivisa — 3 dicembre 2026

Eseguita un'ulteriore ispezione in sola lettura della root configurata in `SPLATPOSE_ROOT`.

- La root `/content/drive/MyDrive/SplatPose_shared` esiste.
- Contiene il notebook `00_setup_colab_splatpose.ipynb` e le directory `data/`, `detector/`, `runs/`, `splats/`, `synthetic/`.
- L'enumerazione di `data/` non ha restituito alcun elemento: la directory risulta vuota.
- Questo conferma che il Drive è montato e il percorso root è corretto; i dataset e il checkpoint non sono semplicemente collocati in una sottocartella con un nome differente all'interno di `data/`.

**Esito:** nessuna correzione di percorso necessaria. Resta in attesa il caricamento/preparazione dei dati da parte di Marco. Non creare directory vuote come sostituto dei dataset e non avviare la pipeline.

### Primo allineamento di `train_and_pose_est.py` — 3 dicembre 2026

- Il dataset di default viene ora risolto tramite `paths.mad_subsets_dir() / "0.8_0" / "pose"`; resta disponibile `-data_path` come override esplicito.
- L'output del modello 3DGS viene ora indirizzato a `paths.splat_dir(run_name, classe)`, con nome run configurabile tramite `-run_name` e default `<prefix>_s<seed>`.
- Lo script rifiuta classi fuori da `paths.CLASSES` e interrompe l'esecuzione con un errore esplicito se la directory dati della classe non esiste.
- La logica di training 3DGS, i parametri (incluse iterazioni e SH degree 0) e il calcolo delle metriche esistenti sono stati mantenuti.

**Verifica successiva di `pose_estimation.py` — 3 dicembre 2026**

L'ispezione del file sul branch ha confermato che le funzioni sono già predisposte per il contratto condiviso:
- `main_pose_estimation(..., data_dir=None, iteration=30000)` usa `paths.mad_dir()` come default per il dataset originale e costruisce il PLY usando la directory modello e l'iterazione esplicita.
- `evaluate_pose_estimation(..., data_dir=None, iteration=30000)` usa `paths.mad_subsets_dir() / "0.8_0"` per le classi del progetto e accetta override espliciti di dataset e iterazione.
- Entrambe verificano che la directory della classe e il PLY richiesto esistano prima di proseguire.
- `train_and_pose_est.py` passa già esplicitamente `data_dir=paths.mad_subsets_dir() / "0.8_0"` e `iteration=config["3dgs_iters"]`.

Non è stata introdotta una modifica artificiale a `pose_estimation.py`: il comportamento richiesto è già presente nel branch. Gli interventi successivi hanno allineato anche `train_and_render.py` e il caricamento del checkpoint in `utils_pose_est.py`. La pipeline non è ancora stata eseguita end-to-end perché i dati non sono presenti sul Drive.


### Allineamento di `train_and_render.py` e checkpoint LoFTR — 3 dicembre 2026

- `train_and_render.py` importa ora `common.paths` e usa `paths.mad_3dgs_dir()` come dataset predefinito; resta disponibile `-data_path` per un override.
- L'output dello splat è ora `paths.splat_dir(run_name, classe)`, non più una sottocartella dentro il dataset. Il nome run è configurabile con `-run_name` e, per default, è `<prefix>_s<seed>`.
- Lo script accetta solo le quattro classi del progetto e interrompe l'esecuzione con un messaggio esplicito se la directory dati della classe manca.
- I percorsi passati al parser 3DGS sono convertiti esplicitamente in stringhe.
- La chiamata a `main_pose_estimation()` passa `paths.mad_dir()` e l'iterazione configurata, coerentemente con il dataset originale MAD-Sim e con il numero di iterazioni effettivamente richiesto.
- `utils_pose_est.pose_retrieval_loftr()` usa ora `paths.loftr_checkpoint()` come default; accetta anche `checkpoint_path` esplicito e segnala chiaramente se il file non esiste.
- La configurazione LoFTR, il flag `temp_bug_fix`, il criterio di matching e la selezione della posa non sono stati modificati. Il checkpoint viene caricato con `map_location="cpu"` prima di spostare il matcher su CUDA.

**Limite di verifica:** le modifiche sono state committate su GitHub, ma non sono ancora state eseguite nel runtime Colab. Non è stato possibile fare un test end-to-end perché dataset MAD-Sim, MAD-Sim_3dgs, subset e checkpoint LoFTR risultano assenti dal Drive condiviso.
## 3. Attività richieste o utili agli altri ruoli

### Marco — Ruolo B

- Scaricare/preparare MAD-Sim e il checkpoint LoFTR.
- Caricare una sola copia dei file nel Drive condiviso, rispettando i percorsi del contratto:
  - `data/MAD-Sim/`
  - `data/loftr/indoor_ds_new.ckpt`
- Preparare gli output previsti dalla pipeline di preparazione, in particolare `MAD-Sim_3dgs` e i subset per le ablation, coordinandosi con A sui percorsi definitivi.
- Segnalare quando i file sono disponibili e comunicare eventuali differenze nella struttura delle cartelle.

**Dipendenza per A:** il primo run reale su `02Unicorn` richiede almeno MAD-Sim e il checkpoint LoFTR accessibili dal Drive.

### Sebastiano — Ruolo C

- Proseguire lo studio di `GaussianModel` e delle operazioni sui tensori per l'editing dello splat.
- Sviluppare le operazioni Stains, Missing e Burrs e la generazione delle maschere, secondo il contratto dati.
- Per i test integrati, utilizzare lo splat condiviso prodotto da A quando sarà disponibile.

### Gabriele — Ruolo D

- Proseguire lo sviluppo delle teste detector single-stream e two-stream e dei relativi test con dati segnaposto/sintetici.
- Allineare input, output e percorsi al contratto dati.
- Per gli esperimenti sullo splat reale e sul dataset sintetico definitivo, coordinarsi con C e usare gli artefatti condivisi quando saranno pronti.

## 4. Prossimi passi del ruolo A

1. Verificare la presenza effettiva e la struttura dei dataset e del checkpoint sul Drive condiviso, senza avviare training finché i dati necessari non sono disponibili.
2. Eseguire nel runtime Colab i controlli statici e i test disponibili sui file aggiornati; correggere eventuali errori emersi.
3. Verificare che Marco abbia caricato MAD-Sim e il checkpoint LoFTR e che abbia preparato `MAD-Sim_3dgs` e i subset con la struttura attesa.
4. Copiare lo snapshot dell'ambiente nel Drive condiviso, se utile al team, senza inserire nel repository dataset, checkpoint, splat o immagini generate.
5. Solo dopo la disponibilità dei dati, lanciare il primo esperimento controllato su `02Unicorn`.

## 5. Stato delle dipendenze

- **Completato da A:** setup CUDA nel runtime personale, compilazione e verifica delle due estensioni.
- **Completato da A:** estensione di `common.paths.py`, verifica dei percorsi in Colab e test automatici `tests/test_common.py` (18 passed).
- **Completato da A a livello di codice:** allineamento di `train_and_pose_est.py` e `train_and_render.py` ai percorsi del contratto dati, con destinazioni splat sotto `splats/<run>/<classe>/` e iterazione esplicita nella chiamata a pose estimation.
- **Verificato da A:** `pose_estimation.py` usa già i percorsi MAD-Sim centralizzati, supporta dataset e iterazione espliciti e controlla la presenza di dataset e PLY.
- **Completato da A a livello di codice:** centralizzazione del percorso del checkpoint LoFTR in `utils_pose_est.py` con override esplicito e controllo di esistenza.
- **Completato in Colab sul branch aggiornato:** compilazione sintattica dei file aggiornati senza errori e suite automatica completa (18 passed in 7.69s).
- **In attesa di Marco:** caricamento di MAD-Sim e del checkpoint LoFTR sul Drive condiviso; preparazione e conferma della struttura degli output `MAD-Sim_3dgs` e dei subset. Il controllo Colab del 3 dicembre ha confermato che queste cartelle non sono ancora presenti.
- **Non ancora completato:** training 3DGS, stima pose e valutazione end-to-end su `02Unicorn`.

> Questo aggiornamento documenta soltanto ciò che è stato verificato e le attività pianificate. La compilazione delle estensioni e il superamento dei test dei percorsi non equivalgono alla riproduzione end-to-end di SplatPose.


---

## Decisione sui subset e allineamento della pose estimation — 4 dicembre 2026

**Decisione operativa condivisa:** per proseguire si utilizzano i subset già caricati da Marco, `0.2_0` e `0.5_0`. Non si attende `0.8_0`, non si rigenerano i subset e non si modificano i dati condivisi. I due split restano configurazioni sperimentali distinte: ogni run deve riportare esplicitamente quale subset usa.

### Correzioni al codice

- `train_and_pose_est.py` richiede ora `-subset 0.2_0` oppure `-subset 0.5_0`: la scelta non è implicita.
- Il percorso predefinito è `$SPLATPOSE_ROOT/data/MAD-Sim_Subsets/<subset>/pose`, e l'eventuale `-data_path` sostituisce la root del dataset pose.
- La stessa directory selezionata viene passata a `evaluate_pose_estimation`, evitando che training e valutazione leggano subset diversi.
- Il nome run predefinito include il subset (`<prefix>_<subset>_s<seed>`) per evitare collisioni tra gli esperimenti.
- La classe predefinita è stata corretta a `02Unicorn`, una delle quattro classi ammesse dal progetto.
- Il default di `evaluate_pose_estimation` per le classi del progetto punta a `MAD-Sim_Subsets/0.5_0/pose`; il flusso di esperimento principale passa comunque il percorso selezionato in modo esplicito.

### Distinzione delle sorgenti dati

- `MAD-Sim_3dgs` resta il dataset preparato per il training/render dello splat nel flusso `train_and_render.py`.
- `MAD-Sim_Subsets/<subset>/pose` è il dataset pose usato dal flusso quantitativo `train_and_pose_est.py` e dalla relativa valutazione.
- La directory `ano` dei subset non viene usata da questo script.

### Stato e verifiche ancora necessarie

La modifica dei percorsi non equivale a una verifica end-to-end. Dopo l'aggiornamento del branch occorre:
1. clonare/aggiornare il branch in un runtime Colab nuovo senza cancellare eventuali copie locali da preservare;
2. eseguire compileall e l'intera suite pytest;
3. verificare in sola lettura che entrambe le directory `0.2_0/pose` e `0.5_0/pose` contengano le quattro classi e i file attesi;
4. ricostruire e verificare le estensioni CUDA nel runtime corrente;
5. solo dopo questi controlli, avviare un primo run controllato su `02Unicorn`, con subset e nome run espliciti.

Le sezioni precedenti che riportano l'assenza dei dati o l'attesa di `0.8_0` descrivono lo stato storico del 3 dicembre e sono superate da questa decisione e dall'inventario del Drive verificato il 3 dicembre.


---

## Stato operativo e verifica Colab aggiornata — 4 dicembre 2026 (14:50 UTC)

### Ambiente e dati verificati nel runtime corrente

- Runtime Colab: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, GPU NVIDIA Tesla T4 (compute capability 7.5, circa 14,56 GiB VRAM).
- `simple-knn` compilato e installato nel clone `/content/SplatPose-A1`; import riuscito e smoke test `distCUDA2` su 32 punti CUDA superato, con output `(32,)` e valori finiti.
- `diff-gaussian-rasterization` compilato e installato nello stesso clone; import riuscito e smoke test del rasterizer su una scena artificiale superato: immagine RGB `(3, 32, 32)` e radii `(1,)`.
- Per compilare il rasterizer è stata applicata una modifica locale al submodule `diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h`: include di `<cstddef>` e `<cstdint>` e qualificazione dei tipi standard con `std::`. La modifica è locale al runtime/clone e non è stata committata né pubblicata. Se il runtime viene ricreato, sarà necessario riapplicarla prima di ricompilare, a meno che venga successivamente resa riproducibile nel setup.
- Google Drive montato correttamente. `SPLATPOSE_ROOT=/content/drive/MyDrive/SplatPose_shared` configurato dopo aver verificato che la root esista.
- Verificati come presenti: `data/MAD-Sim`, `data/MAD-Sim_3dgs`, `data/MAD-Sim_Subsets/0.2_0/pose`, `data/MAD-Sim_Subsets/0.5_0/pose`, `data/loftr/indoor_ds_new.ckpt`, `splats/`, `runs/`, `synthetic/`, `detector/`.

### Inventario delle immagini e dei file pose

- In `MAD-Sim_3dgs`, per ognuna delle classi `02Unicorn`, `03Mallard`, `07Owl`, `16Cat`: 210 immagini train, 10 immagini test, `transforms_train.json` e `transforms_test.json` presenti.
- Nel subset `0.2_0/pose`, per ciascuna classe: 42 immagini train e 168 test; entrambi i file transforms presenti.
- Nel subset `0.5_0/pose`, per ciascuna classe: 105 immagini train e 105 test; entrambi i file transforms presenti.
- Decisione invariata: utilizzare i dati già caricati da Marco, mantenere distinti `0.2_0` e `0.5_0`, non generare `0.8_0` e non rigenerare gli split.

### Verifiche software sul clone A1

- Clone attivo: `/content/SplatPose-A1`, branch `a/A1-colab-environment`, HEAD noto `5683b8b` prima delle prove CUDA.
- Suite automatica: 18 test superati nel clone A1 (8,65 s, prima del ripristino del runtime GPU).
- Nel runtime GPU corrente, entrambe le estensioni CUDA sono state compilate, importate ed eseguite con smoke test dedicati.
- Queste prove verificano ambiente, compilazione e operazioni CUDA isolate; non costituiscono ancora un'esecuzione end-to-end di SplatPose.

### Ispezione di `train_and_render.py` e parametri del primo run

Il flusso `train_and_render.py`:
- usa per default `$SPLATPOSE_ROOT/data/MAD-Sim_3dgs` come root del dataset 3DGS;
- salva lo splat in `$SPLATPOSE_ROOT/splats/<run_name>/<classe>/`;
- usa per default la classe `02Unicorn`, il prefisso `to_delete`, seed `0`, `k=175` e `gauss_iters=30000`;
- esegue il training per default (`-train 1`) e non attiva Weights & Biases per default (`-wandb 0`);
- dopo il training chiama `main_pose_estimation` sul MAD-Sim originale (`paths.mad_dir()`), usando la stessa iterazione configurata per il training;
- prosegue poi con la valutazione PAD/anomaly detection.

Non è stato ancora avviato alcun training né alcuna valutazione end-to-end. Prima del primo run occorre definire un nome univoco e controllare che le dipendenze/checkpoint della fase PAD siano disponibili. Non ridurre arbitrariamente le 30.000 iterazioni nel run sperimentale: un eventuale smoke run a iterazioni ridotte va identificato chiaramente come test tecnico e non confrontato con i risultati sperimentali.

### Stato aggiornato e prossime attività

**Completato:** setup CUDA nel runtime corrente; build e smoke test delle due estensioni; Drive montato; dataset e checkpoint presenti; inventario immagini/transforms verificato per le quattro classi e per entrambi i subset pose; 18 test automatici già superati sul clone A1.

**In corso:** preparazione del primo esperimento end-to-end controllato su `02Unicorn`, mantenendo distinti il flusso `train_and_render.py` e il flusso quantitativo `train_and_pose_est.py`.

**Non ancora eseguito:** training 3DGS, pose estimation LoFTR su dati reali, valutazione PAD e produzione di artefatti sperimentali.

**Prossimi passi:**
1. verificare da Colab la presenza delle dipendenze e dei pesi richiesti dalla fase PAD e controllare che i percorsi MAD-Sim e LoFTR siano leggibili;
2. scegliere un `-run_name` univoco per `02Unicorn` e verificare lo spazio disponibile nella cartella di output;
3. eseguire il primo run controllato di `train_and_render.py`, senza sovrascrivere artefatti condivisi;
4. verificare i file generati e gli output della pose estimation prima di estendere il lavoro alle altre tre classi;
5. in seguito eseguire separatamente `train_and_pose_est.py` per `0.2_0` e `0.5_0`, registrando il subset nel nome di ogni run.

> La disponibilità dei dati e il superamento degli smoke test CUDA non equivalgono alla riproduzione end-to-end: il primo training reale deve ancora essere eseguito e valutato.


### Verifica dipendenze aggiuntive per il primo run — 4 dicembre 2026 (14:53 UTC)

- Installati nel runtime Colab corrente i pacchetti `kornia` e `plyfile`.
- Verificati gli import `kornia`, `plyfile`, `PlyData` e `PlyElement`; versioni/ambiente rilevati: Kornia 0.9.2, PyTorch 2.14.1+cu130, CUDA disponibile.
- Il modulo `plyfile` viene importato da `/usr/local/lib/python3.13/dist-packages/plyfile.py`.

**Esito:** le due dipendenze prima mancanti sono ora installate e gli import sono riusciti. Restano da verificare il caricamento effettivo del checkpoint LoFTR, la configurazione e gli eventuali pesi del modello PAD/EfficientNet, oltre allo spazio di output. Nessun training è stato avviato.


### Compatibilità LoFTR/Kornia e checkpoint — 4 dicembre 2026 (14:56 UTC)

- Nel clone Colab `/content/SplatPose-A1`, aggiornato localmente `PAD_utils/utils/fine_matching.py`: l'import `from kornia.utils.grid import create_meshgrid` è stato sostituito con `from kornia.geometry import create_meshgrid`, API non deprecata disponibile in Kornia 0.9.2.
- Installata e verificata la dipendenza `yacs`, richiesta da `PAD_utils/utils/cvpr_ds_config.py`.
- Import di `PAD_utils.loftr` riuscito dopo la correzione e l'installazione di YACS.
- Checkpoint `data/loftr/indoor_ds_new.ckpt` presente; caricamento CPU dello state dict riuscito e `load_state_dict` completato senza errori.
- Modello LoFTR inizializzato in modalità eval e trasferito correttamente su `cuda:0`.

**Esito:** LoFTR e il relativo checkpoint sono verificati nel runtime corrente. La modifica Kornia è al momento locale al clone Colab e non è ancora committata. Resta da inizializzare/verificare il modello PAD/EfficientNet-B4 e controllare i relativi pesi prima di qualsiasi training.


### Inizializzazione backbone PAD/EfficientNet-B4 — 4 dicembre 2026 (14:57 UTC)

- Letta `PAD_utils/config_effnet.yaml`: backbone `models.backbones.efficientnet_b4`, `pretrained: True`, `outblocks: [1, 5, 9, 21]`, `outstrides: [2, 4, 8, 16]` dopo `update_config`.
- `ModelHelper(config.net)` ha inizializzato EfficientNet-B4 correttamente nel runtime Colab.
- Scaricati i pesi pretrained `efficientnet-b4-6ed6700e.pth` (74.4 MB) dal repository EfficientNet-PyTorch; download completato.
- Modello spostato su CUDA; 19,341,616 parametri; `next(model.parameters()).is_cuda == True`.

**Esito:** inizializzazione del backbone verificata, inclusi download e caricamento dei pesi pretrained. Il forward del backbone non è ancora stato testato; non è stato avviato training PAD/3DGS.


### Forward PAD/EfficientNet-B4 su CUDA — 4 dicembre 2026 (14:58 UTC)

- Eseguito forward di `ModelHelper` con input sintetico `torch.randn(1, 3, 224, 224)` su CUDA e `torch.no_grad()`.
- Output: lista di quattro feature map, tutte su `cuda:0` e con valori finiti:
  - `(1, 24, 112, 112)`
  - `(1, 32, 56, 56)`
  - `(1, 56, 28, 28)`
  - `(1, 160, 14, 14)`

**Esito:** forward del backbone PAD/EfficientNet-B4 verificato su GPU. La verifica riguarda il backbone isolato con input sintetico, non l'intera pipeline PAD né il training 3DGS/pose/anomaly detection. Prima del primo run resta da controllare il flusso completo, gli argomenti/dataset e la disponibilità degli artefatti di output.


### Verifica allineamento MAD-Sim e correzione ordinamento DatasetPose — 4 dicembre 2026 (15:05 UTC)

- Per tutte e quattro le classi (`02Unicorn`, `03Mallard`, `07Owl`, `16Cat`) verificati 210 file immagine nella directory `train/good` e 210 frame in `transforms.json`.
- Verificato che gli indici numerici delle immagini (`000.png`–`209.png`) coincidono, in ordine, con gli indici numerici nei `file_path` dei 210 frame (`0.png`–`209.png`). Conteggi e ordine risultano coerenti in tutte le classi.
- Individuato un bug in `DatasetPose`: il sort precedente estraeva l'indice assumendo un underscore nel nome del file e falliva sui nomi reali `000.png`, `001.png`, ecc.
- Corretto `utils_pose_est.py` per ordinare usando il basename senza estensione: `int(os.path.splitext(os.path.basename(x))[0])`.
- Commit pubblicato su `a/A1-colab-environment`: `860d32da2a5e9e76cdfb5c36fe36d9e76f3ae0cb` (`fix: sort pose images by numeric filename`).

**Limiti della verifica:** la corrispondenza per indice è stata verificata con una cella diagnostica su Drive; non è ancora stato eseguito il caricamento effettivo di `DatasetPose` dopo la correzione, né un test end-to-end di pose estimation. Il training resta non avviato.

**Prossimo passo:** aggiornare il clone Colab dal branch A1 e verificare il caricamento reale di `DatasetPose` sulle quattro classi, controllando lunghezza, primi/ultimi nomi e shape delle immagini/pose prima di procedere.


### Verifica effettiva dei loader MAD-Sim e dei subset pose — 4 dicembre 2026 (15:27 UTC)

- Aggiornato il clone Colab /content/SplatPose-A1 con fast-forward fino a e917af2; il branch locale e origin/a/A1-colab-environment risultano allineati. Le modifiche locali a PAD_utils/utils/fine_matching.py e ai submodule sono state preservate.
- Eseguito il caricamento effettivo di DefectDataset sul MAD-Sim originale per tutte le quattro classi:
  - 02Unicorn: train 210, test 242, frame train 210.
  - 03Mallard: train 210, test 237, frame train 210.
  - 07Owl: train 210, test 230, frame train 210.
  - 16Cat: train 210, test 343, frame train 210.
- Eseguito il caricamento effettivo di DatasetPose per tutte le quattro classi e per entrambi i subset:
  - 0.2_0: 42 train e 168 test per classe; 42 frame train.
  - 0.5_0: 105 train e 105 test per classe; 105 frame train.
- Per entrambi i subset e tutte le classi, il campionamento di un elemento train e test è riuscito. Le immagini hanno shape (3, 800, 800) e le pose shape (7,).

**Esito:** i loader reali MAD-Sim originale e subset pose sono stati eseguiti con successo nel runtime Colab aggiornato. Conteggi, frame e shape corrispondono alle dimensioni attese. I conteggi test del MAD-Sim originale variano per classe in base ai dati presenti e sono stati registrati sopra; non indicano un errore del loader.

**Ancora da verificare prima del primo run:** corrispondenza e presenza delle maschere ground_truth per tutte le classi; robustezza di main_pose_estimation sul test set (in particolare il codice che stampa i primi cinque elementi); preflight completo degli output e degli argomenti del run. Nessun training 3DGS, pose estimation su dati reali o valutazione PAD end-to-end è stato avviato.


### Verifica copertura maschere ground truth MAD-Sim — 4 dicembre 2026 (15:28 UTC)

- Controllate in sola lettura tutte le immagini di test delle categorie anomale Burrs, Missing e Stains per le quattro classi del progetto.
- Convenzione verificata: per ogni immagine `<stem><ext>` è presente la maschera `ground_truth/<categoria>/<stem>_mask<ext>`.
- Conteggi verificati:
  - 02Unicorn: Burrs 55, Missing 132, Stains 35; maschere mancanti 0.
  - 03Mallard: Burrs 27, Missing 157, Stains 33; maschere mancanti 0.
  - 07Owl: Burrs 41, Missing 115, Stains 44; maschere mancanti 0.
  - 16Cat: Burrs 98, Missing 151, Stains 58; maschere mancanti 0.
- Totale: 946 immagini anomale controllate, 0 maschere mancanti.

**Esito:** copertura e naming delle maschere ground truth verificati per tutte le immagini anomale di test delle quattro classi. Il controllo è strutturale (esistenza dei file), non una validazione del contenuto/pixel delle maschere. Nessun file è stato modificato e nessun training è stato avviato.


### Preparazione del run WSL su RTX 5070 Ti — 11 dicembre 2026

- Predisposto il checkout WSL Ubuntu 22.04 sul branch `a/A1-colab-environment`, HEAD `726690b`; le modifiche locali non sono state committate né inviate.
- Ambiente verificato: Python 3.10, PyTorch 2.7.0+cu128, CUDA disponibile sulla NVIDIA GeForce RTX 5070 Ti (compute capability 12.0). I smoke test CUDA di `simple-knn` e `diff-gaussian-rasterization` erano già riusciti.
- Caricati su CUDA il checkpoint LoFTR e il backbone PAD EfficientNet-B4. Eseguito un forward PAD con input sintetico 224×224; le quattro feature map hanno shape attese e valori finiti. I pesi EfficientNet mancanti nella cache WSL sono stati scaricati dal repository pubblico upstream (74,4 MB); non è stato acquistato alcun servizio.
- Generati `results/test_index/<classe>.csv` per tutte le quattro classi: 242 righe per 02Unicorn, 237 per 03Mallard, 230 per 07Owl e 343 per 16Cat. Verificata la corrispondenza fra percorsi e label binarie dell'indice e il loader MAD-Sim; maschere mancanti: 0.
- Verificati per ogni classe i file `transforms_train.json` e `transforms_test.json`; le cartelle di output previste per `default_s0` risultano libere.
- Preparata la pipeline A3 con checkpoint riprendibili, indice test verificato al resume, cache per posa completata, LoFTR caricato una volta per run, pose coarse/final, riferimenti 400×400, mappe grezze 224×224 float16, metriche condivise e tempi. Il render salvato viene ricalcolato dopo l'ultimo passo di raffinamento per corrispondere alla posa finale.
- Verifiche non di training superate: parsing sintattico dei tre file modificati, `train_and_render.py --help`, `pip check` e `git diff --check`.

**Limiti e stato:** non è ancora stato eseguito un run end-to-end con training 3DGS, stima pose e valutazione; il codice A3 rimane una modifica locale non committata. I dati e i risultati del run saranno locali sotto `SPLATPOSE_ROOT=/home/dragonlif3/SplatPose_local`: il remote rclone attualmente autenticato ha scope `drive.readonly`, quindi gli artefatti non si sincronizzeranno automaticamente sul Drive condiviso. Nessun training è stato avviato.

**Prossimi passi:** decidere come trasferire in modo affidabile gli artefatti locali sul Drive condiviso (ri-autorizzare rclone con permesso di scrittura oppure copiarli manualmente dopo il run), poi effettuare una revisione finale del comando e avviare il primo training su una classe. Conservare checkpoint e nome run univoco per poter riprendere un'interruzione.


### Rclone con accesso in scrittura su Drive — 11 dicembre 2026

- Creato un nuovo client OAuth desktop e aggiornato in modo silenzioso il remote locale `splatdrive`; il file JSON scaricato è rimasto sul PC e nessuna credenziale è stata aggiunta al repository o ai documenti.
- Rinnovata l'autorizzazione Google con scope `drive`. Verificati la quota del Drive (400 GiB totali, 373,106 GiB liberi) e l'accesso alla struttura `SplatPose_shared/{data,detector,runs,splats,synthetic}`.
- Rimosso dalla Google Auth Platform il vecchio client OAuth `rclone-splatdrive`; il nuovo client `rclone-splatdrive-20261211` resta attivo.

**Stato:** accesso Drive e permessi configurati. Non è stato ancora caricato un file di prova né trasferito alcun artefatto; il primo upload sarà quello concordato per la run. Training non avviato.

---

## Primo esperimento completato su 02Unicorn — 15 dicembre 2026

### Ambiente WSL e verifiche del codice

- Ambiente: WSL Ubuntu 22.04, NVIDIA GeForce RTX 5070 Ti, PyTorch 2.7.0+cu128.
- Branch: `a/A1-colab-environment`, HEAD `726690b`.
- Verificato il caricamento del checkpoint 3DGS esistente su GPU: 70.914 Gaussiane.
- Verificato il caricamento del modello PAD EfficientNet-B4 e delle estensioni CUDA.
- Implementata la validazione dei metadati delle run, per impedire il riutilizzo di output con configurazioni incompatibili.
- Implementata la validazione delle cache pose, controllando struttura, valori numerici, tempi e immagini di riferimento.
- Aggiunti test automatici per i nuovi controlli.
- Suite pytest completata: **29 test superati**.

### Provenienza e configurazione dell'esperimento

- Classe: `02Unicorn`.
- Run: `a1_02unicorn_30k_uint8_wsl_pose`.
- Training 3DGS: checkpoint preesistente, addestrato su Google Colab.
- Iterazioni 3DGS: 30.000.
- Seed: 0.
- Parametro K: 175.
- Viste di training: 210.
- Dataset 3DGS: `MAD-Sim_3dgs/02Unicorn`.
- Dataset di valutazione: `MAD-Sim`.
- Immagini di test elaborate: 242.

Il checkpoint riutilizzato è:
`splats/a1_02unicorn_30k_uint8_s0/02Unicorn/point_cloud/iteration_30000/point_cloud.ply`.

La pose estimation e l'anomaly scoring sono stati eseguiti localmente in WSL. Non è stato ripetuto il training 3DGS.

### Pose estimation

- Elaborate tutte le 242 immagini di test.
- Completata la stima delle pose coarse e refined.
- Salvate le pose e i relativi tempi per immagine.
- Salvate 242 immagini di riferimento e 242 cache pose.
- Durata cumulativa coarse estimation: circa 1.530,75 secondi.
- Durata cumulativa refinement: circa 941,08 secondi.
- Tempo complessivo delle due fasi: circa 2.471,83 secondi (41 minuti e 12 secondi).

### Anomaly scoring e metriche

Completato lo scoring di tutte le 242 immagini.

- Tempo medio di scoring: circa 48,56 ms per immagine.
- Tempo complessivo stimato: circa 11,75 secondi.
- Generate e salvate le anomaly map con shape `(242, 224, 224)` e dtype `float16`.
- Le mappe sono state verificate: tutti i valori sono finiti.

Risultati complessivi:

| Metrica | Risultato |
|---|---:|
| Image AUROC | 99,08% |
| Pixel AUROC | 99,59% |
| AUPRO | 95,51% |

Risultati per categoria:

| Categoria | Immagini | Image AUROC | Pixel AUROC |
|---|---:|---:|---:|
| Burrs | 75 | 97,18% | 99,52% |
| Missing | 152 | 100,00% | 99,52% |
| Stains | 55 | 98,57% | 99,91% |

L'indice comprende 242 immagini: 132 Missing, 55 Burrs, 35 Stains e 20 good. Le 20 immagini good non hanno una maschera ground truth, come previsto; non risultano maschere mancanti per le immagini anomale.

### Artefatti salvati

Cartella della run:
`$SPLATPOSE_ROOT/runs/a1_02unicorn_30k_uint8_wsl_pose/02Unicorn/`

Sono stati salvati:

- `meta.json`: configurazione e provenienza della run.
- `metrics.json`: metriche complessive e per categoria.
- `times.json`: tempi di pose estimation e anomaly scoring.
- `coarse_poses.npy` e `est_poses.npy`: pose stimate.
- `coarse_ms.npy` e `refinement_ms.npy`: tempi per immagine.
- `anomaly_maps.npy`: mappe di anomalia.
- `refs/`: immagini di riferimento.
- `pose_cache/`: cache delle pose.

Sono inoltre disponibili i log delle due fasi:
- `runs/a1_02unicorn_30k_uint8_wsl_pose.log`
- `runs/a1_02unicorn_30k_uint8_wsl_pose_scoring.log`

Registrato il risultato in:
`results/p1_reproduction.csv`.

### Stato attuale e prossimi passi

**Completato:**
- Setup e verifiche dell'ambiente WSL.
- Validazione dei metadati e delle cache pose.
- 29 test automatici superati.
- Riutilizzo del checkpoint 3DGS Colab.
- Pose estimation su tutte le 242 immagini.
- Anomaly scoring su tutte le 242 immagini.
- Salvataggio di metriche, tempi e artefatti.
- Registrazione dei risultati nel CSV di riproduzione.

**Da fare:**
1. Aggiornare e verificare la documentazione del progetto.
2. Preparare il trasferimento degli artefatti sul Drive condiviso, verificando l'integrità dei file.
3. Valutare la ripetizione dell'esperimento sulle altre tre classi: `03Mallard`, `07Owl` e `16Cat`.
4. Confrontare i risultati con i riferimenti sperimentali del progetto.
5. Eseguire la revisione finale delle modifiche locali prima di proporre un commit.

**Nota metodologica:** questo risultato documenta il riutilizzo di un checkpoint 3DGS addestrato su Colab, seguito da pose estimation e anomaly scoring in WSL. Non va descritto come un nuovo training 3DGS eseguito su WSL né come una riproduzione completa dell'intero esperimento in un'unica sessione.

Gli artefatti sono attualmente salvati nella root locale WSL (`SPLATPOSE_ROOT`). Il loro trasferimento sul Drive condiviso deve ancora essere verificato.

---

## 16 dicembre 2026 – Completamento delle quattro pipeline

### Stato degli esperimenti

Sono state completate le pipeline per tutte e quattro le classi:

| Classe | Run | Training 3DGS | Image AUROC | Pixel AUROC | AUPRO | Immagini |
|---|---|---|---:|---:|---:|---:|
| 02Unicorn | `a1_02unicorn_30k_uint8_wsl_pose` | Checkpoint Colab riutilizzato | 99,08% | 99,59% | 95,51% | 242 |
| 03Mallard | `a1_03mallard_30k_uint8_s0` | 30k WSL | 98,02% | 99,71% | 97,06% | 237 |
| 07Owl | `a1_07owl_30k_uint8_s0` | 30k WSL | 87,55% | 99,21% | 94,46% | 230 |
| 16Cat | `a1_16cat_30k_uint8_s0` | 30k WSL | 81,02% | 99,13% | 94,16% | 343 |

### Configurazione sperimentale

Per tutte le classi:
- Iterazioni 3DGS: 30.000.
- Seed: 0.
- SH degree: 0.
- Pose refinement K: 175.
- Viste di training: 210.
- Anomaly scoring e valutazione eseguiti localmente in WSL.

**Nota sulla provenienza:** per 02Unicorn è stato riutilizzato un checkpoint precedentemente addestrato su Google Colab. Per 03Mallard, 07Owl e 16Cat il training 3DGS è stato eseguito in WSL.

### Tempi delle ultime tre pipeline

| Classe | Training 3DGS | Pose estimation |
|---|---:|---:|
| 03Mallard | 259,56 s | 40 min 5 s |
| 07Owl | circa 252 s | 40 min 40 s |
| 16Cat | circa 267 s | 67 min 12 s |

### Verifica degli artefatti

Tutte e quattro le run riportano `status: complete` nei rispettivi metadata.

Per 02Unicorn le metriche complete sono disponibili in `metrics.json`; per le altre tre classi sono presenti anche direttamente in `meta.json`.

Il file `results/p1_reproduction.csv` contiene quattro righe, una per classe, senza duplicati.

### Stato aggiornato del progetto

**Completato:**
- Setup e validazione dell'ambiente WSL.
- Protezione degli output e gestione dei checkpoint.
- Quattro pipeline sperimentali completate.
- Training 3DGS per tre classi e riutilizzo del checkpoint per Unicorn.
- Pose estimation su tutte le immagini di test.
- Anomaly scoring e valutazione per tutte le classi.
- Salvataggio di metriche, tempi e artefatti.
- Registrazione dei quattro risultati in `results/p1_reproduction.csv`.

**Ancora da fare:**
1. Verificare e completare il backup degli artefatti su Google Drive condiviso.
2. Recuperare e confrontare i riferimenti sperimentali originali.
3. Consolidare il confronto dei risultati, anche per categoria di anomalia.
4. Completare i test e la revisione finale delle modifiche Git.
5. Preparare commit e push, previa approvazione.

**Conclusione:** le quattro pipeline sono state completate con successo. Il Pixel AUROC supera il 99% su tutte le classi, mentre l'Image AUROC mostra una maggiore variabilità, soprattutto per Owl e Cat.

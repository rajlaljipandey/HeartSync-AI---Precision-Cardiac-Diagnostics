# HeartSync AI 🫀

> **Precision Cardiac Diagnostics Through Explainable AI**  
> Clinical decision support powered by machine learning with transparent, interpretable insights for healthcare professionals.

---

## 🏥 Overview

**HeartSync AI** is an advanced clinical decision support system that leverages explainable artificial intelligence to assess cardiac risk profiles. Built for medical professionals who demand both accuracy and transparency, HeartSync combines state-of-the-art ensemble learning with intuitive SHAP-based interpretability to provide actionable insights into patient cardiovascular health.

Unlike traditional black-box models, HeartSync AI prioritizes **clinical trust** by revealing exactly which factors contribute to each risk assessment—empowering physicians to make informed decisions backed by data-driven evidence.

### 🎯 Core Mission

To bridge the gap between cutting-edge machine learning and real-world clinical practice by delivering:
- **Accurate** cardiac risk predictions using validated ML algorithms
- **Transparent** explanations that clinicians can trust and understand
- **Actionable** insights formatted for immediate clinical integration
- **Professional** documentation ready for medical review

---

## 🏗️ System Architecture

HeartSync AI follows a modular, production-ready architecture designed for clinical environments:

```
Patient Intake → Feature Processing → XGBoost Prediction → SHAP Analysis → Clinical Report
```

### Architecture Flow

1. **Data Collection Layer**  
   Multi-step wizard interface collects 15 clinical parameters across demographics, vitals, symptoms, and advanced cardiac metrics.

2. **Feature Engineering Pipeline**  
   Raw clinical data undergoes intelligent transformation:
   - `age_bp_factor`: Composite risk indicator (Age × Resting BP)
   - `chol_hr_ratio`: Metabolic-cardiac efficiency metric (Cholesterol ÷ Max Heart Rate)

3. **Prediction Engine**  
   XGBoost ensemble model trained on validated cardiac datasets generates probability-based risk scores with confidence intervals.

4. **Explainability Layer**  
   SHAP (SHapley Additive exPlanations) computes feature attributions, transforming complex model outputs into interpretable visual summaries.

5. **Reporting Module**  
   Custom PDF generator produces corporate-grade clinical reports with:
   - Risk stratification (Low/Moderate/High)
   - Top contributing factors visualization
   - Clinical recommendations framework
   - Medical disclaimer compliance

---

## ✨ Key Features

### 🧙‍♂️ **Intelligent Wizard Interface**
Clean, three-phase intake process designed for clinical workflows:
- **Step 1**: Patient Admission (Demographics & ID)
- **Step 2**: Clinical Vitals & Diagnostics
- **Step 3**: Results & Interpretation

### 🔍 **Explainable AI Core**
SHAP-powered transparency shows **why** predictions are made:
- Feature importance bar charts
- Waterfall plots for individual predictions
- Directional impact visualization (↑ increases risk / ↓ decreases risk)

### 📊 **Professional Clinical Reporting**
One-page PDF summaries built for medical documentation:
- Rounded risk scores with percentage confidence
- Top 5 contributing factors analysis
- Clinical parameter snapshot
- Compliance-ready medical disclaimers

### 🧩 **Modular & Scalable Codebase**
Production-ready structure for healthcare IT integration:
```
AVUSHMAN/
├── data/
│   └── ayushman_clean.csv          # Preprocessed clinical dataset
├── docs/
│   ├── age_risk_analysis.png       # Age-based risk visualization
│   ├── correlation_matrix.png      # Feature correlation heatmap
│   └── target_distribution.png     # Risk class distribution
├── logs/
│   └── model_performance.txt       # Training metrics & validation logs
├── notebooks/                      # Jupyter notebooks for analysis
├── src/
│   ├── ayushman_advanced...        # Advanced feature engineering
│   └── ayushman_model.pkl          # Trained XGBoost model
├── static/                         # UI assets & resources
├── templates/                      # Report templates
├── venv/                           # Python virtual environment
├── ayushman_app.py                 # Main Streamlit application
├── diagnostic_report.pdf           # Generated clinical reports
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies
├── step1_load_data.py              # Data ingestion pipeline
├── step2_visuals.py                # EDA & visualization scripts
├── step3_train_advanced.py         # Advanced model training
├── step3_train_model.py            # Base model training
├── step4_predict_final.py          # Production prediction module
└── step4_predict.py                # Prediction utilities
```

### 🎨 **Modern UI/UX**
Streamlit-powered interface optimized for clinical settings:
- Responsive design for tablets & workstations
- Real-time validation & feedback
- Accessibility-first component design
- Medical iconography & color coding

---

## 🚀 Installation Guide

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 2GB free disk space (for model & dependencies)

### Quick Start

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/heartsync-ai.git
   cd heartsync-ai
   ```
   
   Or download and extract the project folder directly.

2. **Create Virtual Environment** (Recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   **Core Dependencies:**
   - `streamlit>=1.28.0` - Web application framework
   - `xgboost>=2.0.0` - Gradient boosting model
   - `shap>=0.42.0` - Explainability engine
   - `fpdf>=1.7.2` - PDF report generation
   - `pandas>=2.0.0` - Data manipulation
   - `numpy>=1.24.0` - Numerical computing
   - `scikit-learn>=1.3.0` - ML utilities

4. **Run the Application**
   ```bash
   streamlit run ayushman_app.py
   ```

5. **Access the Interface**
   Open your browser and navigate to:
   ```
   http://localhost:8501
   ```

### Docker Deployment (Optional)

For containerized deployment in clinical environments:

```bash
docker build -t heartsync-ai .
docker run -p 8501:8501 heartsync-ai
```

---

## 📋 Clinical Parameters Reference

HeartSync AI analyzes **15 evidence-based cardiac parameters** organized into four clinical domains:

### 👤 Demographics
| Parameter | Code | Description | Range |
|-----------|------|-------------|-------|
| **Age** | `age` | Patient age in years | 29-77 years |
| **Sex** | `sex` | Biological sex | Male (1) / Female (0) |

### 🩺 Vital Signs & Labs
| Parameter | Code | Description | Range | Units |
|-----------|------|-------------|-------|-------|
| **Resting Blood Pressure** | `trestbps` | BP at rest | 94-200 | mm Hg |
| **Serum Cholesterol** | `chol` | Total cholesterol | 126-564 | mg/dl |
| **Fasting Blood Sugar** | `fbs` | FBS > 120 mg/dl | 0 (No) / 1 (Yes) | Boolean |
| **Max Heart Rate** | `thalach` | Maximum HR achieved | 71-202 | bpm |

### 🫁 Cardiovascular Symptoms
| Parameter | Code | Description | Options |
|-----------|------|-------------|---------|
| **Chest Pain Type** | `cp` | Angina classification | 0: Typical Angina<br>1: Atypical Angina<br>2: Non-anginal Pain<br>3: Asymptomatic |
| **Resting ECG** | `restecg` | Electrocardiographic results | 0: Normal<br>1: ST-T Wave Abnormality<br>2: LV Hypertrophy |
| **Exercise-Induced Angina** | `exang` | Angina during exercise | 0: No / 1: Yes |

### 🔬 Advanced Cardiac Metrics
| Parameter | Code | Description | Details |
|-----------|------|-------------|---------|
| **ST Depression** | `oldpeak` | Exercise-induced ST depression | 0.0-6.2 (mm) |
| **Slope** | `slope` | Peak exercise ST segment slope | 0: Upsloping<br>1: Flat<br>2: Downsloping |
| **CA Vessels** | `ca` | Fluoroscopy-visible vessels | 0-3 vessels |
| **Thalassemia** | `thal` | Blood disorder status | 0: Normal<br>1: Fixed Defect<br>2: Reversible Defect |

### 🧬 Engineered Features
| Feature | Formula | Clinical Relevance |
|---------|---------|-------------------|
| **Age-BP Factor** | `age × trestbps` | Compound vascular aging risk |
| **Chol-HR Ratio** | `chol ÷ thalach` | Metabolic-cardiovascular efficiency |

> **Note:** All parameters follow standardized clinical coding systems. Consult clinical documentation for detailed interpretation guidelines.

---

## 📸 Visual Documentation

### Application Interface

#### 🎛️ Patient Intake Wizard
*[Screenshot placeholder: Three-step wizard showing Admission → Vitals → Results flow]*

![Wizard Interface](docs/screenshots/wizard-interface.png)

#### 📊 SHAP Explainability Dashboard
*[Screenshot placeholder: Bar chart showing top contributing factors with color-coded impact]*

![SHAP Analysis](docs/screenshots/shap-visualization.png)

#### 📄 Clinical Report PDF
*[Example clinical report generated by the system]*

![PDF Report](diagnostic_report.pdf)

### Clinical Analytics

#### 📈 Age-Based Risk Analysis
![Age Risk Analysis](docs/age_risk_analysis.png)

#### 🔗 Feature Correlation Matrix
![Correlation Matrix](docs/correlation_matrix.png)

#### 📊 Risk Distribution
![Target Distribution](docs/target_distribution.png)

### Model Performance Metrics

*Detailed training and validation metrics available in: `logs/model_performance.txt`*

---

## 🔐 Medical Disclaimer

**IMPORTANT CLINICAL NOTICE:**

HeartSync AI is a **clinical decision support tool** designed to assist healthcare professionals in cardiac risk assessment. This system is **NOT** intended to:

- Replace professional medical judgment or clinical examination
- Serve as a sole diagnostic instrument for cardiovascular disease
- Provide treatment recommendations without physician oversight
- Be used by patients for self-diagnosis

### Regulatory & Usage Guidelines

1. **Professional Use Only**: This tool must be operated by licensed healthcare providers with appropriate training in cardiovascular medicine.

2. **Supplementary Tool**: All predictions should be correlated with:
   - Complete patient history
   - Physical examination findings
   - Additional diagnostic tests (ECG, echocardiography, stress tests)
   - Current clinical guidelines (AHA/ACC, ESC)

3. **Model Limitations**:
   - Training data based on specific population demographics
   - Performance may vary across ethnic, age, or comorbidity subgroups
   - Not validated for pediatric or pregnant patients
   - Requires periodic recalibration with updated clinical data

4. **Liability**: Anthropic, the model provider, and the development team assume no liability for clinical decisions made using this software. All diagnostic and treatment decisions remain the sole responsibility of the attending physician.

5. **Data Privacy**: Ensure compliance with HIPAA, GDPR, and local healthcare data protection regulations when deploying in clinical environments.

### Validation Status

- **Research Stage**: This system is currently in clinical validation phase
- **Not FDA Cleared**: Not approved as a medical device by regulatory authorities
- **Peer Review**: Pending publication in peer-reviewed medical journals

**For clinical inquiries or to report adverse events, contact:** [medical-safety@heartsync.ai]

---

## 📚 Documentation & Resources

- **Main Application**: `ayushman_app.py` - Streamlit-based clinical interface
- **Data Pipeline**: `step1_load_data.py` - Data ingestion and preprocessing
- **Visualization Suite**: `step2_visuals.py` - Exploratory data analysis
- **Model Training**: 
  - `step3_train_model.py` - Base XGBoost training
  - `step3_train_advanced.py` - Advanced feature engineering
- **Prediction Engine**: 
  - `step4_predict.py` - Core prediction utilities
  - `step4_predict_final.py` - Production inference module
- **Performance Logs**: `logs/model_performance.txt` - Training metrics and validation results

### Research & Validation

- **Dataset**: `data/ayushman_clean.csv` - Preprocessed clinical cardiac data
- **Trained Model**: `src/ayushman_model.pkl` - Production XGBoost classifier
- **Validation Metrics**: Documented in `logs/model_performance.txt`
- **Clinical Visualizations**: Available in `docs/` directory
  - Age-based risk stratification analysis
  - Feature correlation patterns
  - Risk class distribution profiles

---

## 🤝 Contributing

We welcome contributions from the medical informatics community! Please see:
- `CONTRIBUTING.md` for development guidelines
- `CODE_OF_CONDUCT.md` for community standards
- Open issues tagged with `good-first-issue` for newcomers

### Development Workflow

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/clinical-enhancement`)
3. Implement changes with appropriate tests
4. Submit pull request with clinical justification

---

## 📞 Support & Contact

- **Technical Issues**: [GitHub Issues](https://github.com/your-org/heartsync-ai/issues)
- **Clinical Inquiries**: medical@heartsync.ai
- **Commercial Licensing**: enterprise@heartsync.ai
- **Security Reports**: security@heartsync.ai (PGP key available)

---

## 📜 License

This project is licensed under the **MIT License** - see `LICENSE.md` for details.

**Commercial Use Disclaimer**: While the code is open-source, deployment in clinical settings requires compliance with local medical device regulations and institutional review board approval.

---

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for cardiac datasets
- **SHAP Contributors** for explainability framework
- **Streamlit Team** for rapid application development tools
- **Clinical Advisors**: [List institutional partners]

---

## 🔄 Version History

- **v1.0.0** (2024-Q1) - Initial release with XGBoost + SHAP
- **v1.1.0** (2024-Q2) - Enhanced PDF reporting & wizard UI
- **v1.2.0** (Planned) - Multi-model ensemble & LIME integration

---

<div align="center">

**Built with ❤️ for healthcare professionals**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.42+-green.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>
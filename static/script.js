const API_URL = 'http://127.0.0.1:8000';
let storedData = null;
let storedImage = null;



// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const removeFile = document.getElementById('removeFile');
const analyzeBtn = document.getElementById('analyzeBtn');
const loader = document.getElementById('loader');
const errorMessage = document.getElementById('errorMessage');
const resultsSection = document.getElementById('resultsSection');
const resultImage = document.getElementById('resultImage');
const detectionCount = document.getElementById('detectionCount');
const predictionsContainer = document.getElementById('predictionsContainer');
const infoCards = document.getElementById('infoCards');
const analyzeAnother = document.getElementById('analyzeAnother');


// Event Listeners
uploadBox.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFileSelect);
removeFile.addEventListener('click', clearFile);
analyzeBtn.addEventListener('click', analyzeFracture);
analyzeAnother.addEventListener('click', resetApp);


// File Selection Handler
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        fileName.textContent = file.name;
        fileInfo.style.display = 'flex';
        uploadBox.style.display = 'none';
        analyzeBtn.disabled = false;
        errorMessage.style.display = 'none';
    }
}


// Clear File
function clearFile() {
    fileInput.value = '';
    fileInfo.style.display = 'none';
    uploadBox.style.display = 'block';
    analyzeBtn.disabled = true;
}


// Analyze Fracture
async function analyzeFracture() {
    const file = fileInput.files[0];
    if (!file) return;


    const formData = new FormData();
    formData.append('file', file);


    loader.style.display = 'block';
    analyzeBtn.disabled = true;
    errorMessage.style.display = 'none';
    resultsSection.style.display = 'none';


    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });


        const data = await response.json();


        if (data.success) {
            storedData = data;
            storedImage = data.annotated_image;

            // Show patient form first
            document.getElementById("patientForm").style.display = "block";

            // Hide results for now
            resultsSection.style.display = "none";
        }
    } catch (err) {
        showError('Connection error. Make sure the backend server is running on port 8000.');
    } finally {
        loader.style.display = 'none';
        analyzeBtn.disabled = false;
    }
}


// Display Results
function displayResults(data) {
    resultImage.src = data.annotated_image;
    detectionCount.textContent = `${data.predictions.length} detection(s)`;
   
    predictionsContainer.innerHTML = data.predictions.map(pred => `
        <div class="prediction-item">
            <div class="prediction-header">
                <span class="fracture-name">${pred.class}</span>
                <span class="confidence-badge">${pred.confidence}%</span>
            </div>
            <p class="prediction-description">${pred.info.description || ''}</p>
        </div>
    `).join('');


    infoCards.innerHTML = data.predictions
    .map(pred => createInfoCard(pred, data.annotated_image))
    .join('');


    resultsSection.style.display = 'block';
}


// Create Info Card
function createInfoCard(pred, annotatedImage) {
    const info = pred.info;
    if (!info.symptoms) return '';


    const severityClass = `severity-${info.severity?.toLowerCase().replace(/\s+/g, '-') || 'moderate'}`;
   
    return `
    <div class="info-card" style="position: relative; border-radius: 16px; padding: 20px; overflow: hidden; color: black;">
       
        <!-- Semi-transparent background -->
        <div style="
            background-image: url('./image.png');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            opacity: 0.10;
            z-index: 0;
        "></div>


        <!-- Content -->
        <div style="position: relative; z-index: 1;">
            <h3 class="info-card-title">${pred.class}</h3>
           
            <div class="info-section">
                <div class="info-label">⚠️ Symptoms</div>
                <ul class="info-list">
                    ${info.symptoms.map(s => `<li>${s}</li>`).join('')}
                </ul>
            </div>
           
            <div class="info-section">
                <div class="info-label">🔬 Causes</div>
                <ul class="info-list">
                    ${info.causes.map(c => `<li>${c}</li>`).join('')}
                </ul>
            </div>


            <div class="info-section">
                <div class="info-label">🚭 Risk Factors</div>
                <ul class="info-list">
                    ${info.risk_factors.map(t => `<li>${t}</li>`).join('')}
                </ul>
            </div>
           
            <div class="info-section">
                <div class="info-label">💊Possible Treatment</div>
                <ul class="info-list">
                    ${info.treatment.map(t => `<li>${t}</li>`).join('')}
                </ul>
            </div>
           
            <div class="info-section">
                <div class="info-label">🛡️ Prevention</div>
                <ul class="info-list">
                    ${info.prevention.map(p => `<li>${p}</li>`).join('')}
                </ul>
            </div>
           
            <div class="info-section">
                <div class="info-label">📊 Severity</div>
                <span class="severity-badge ${severityClass}">${info.severity}</span>
            </div>
           
            <div class="info-section">
                <div class="info-label">⏱️ Healing Time</div>
                <div class="info-content">${info.healing_time}</div>
            </div>
            <div style="text-align:center; margin-top:20px;">
                <button onclick='downloadPDF(${JSON.stringify(pred)}, "${annotatedImage}")'
                    style="background:#007BFF; color:white; border:none; padding:10px 20px; border-radius:8px; cursor:pointer;">
                    📄 Download Report (PDF)
                </button>
            </div>
        </div>
    </div>
`;


}
async function downloadPDF(prediction, annotatedImage) {
    const response = await fetch(`${API_URL}/generate-pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            prediction: prediction,
            annotated_image: annotatedImage,
            patient: storedData.patient
        })
    });


    if (!response.ok) {
        alert("Failed to generate PDF");
        return;
    }


    const blob = await response.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${prediction.class.replace(/\s+/g, '_')}_Report.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);
}


// Show Error
function showError(message) {
    errorMessage.textContent = '⚠️ ' + message;
    errorMessage.style.display = 'block';
}


// Reset App
function resetApp() {
    clearFile();
    resultsSection.style.display = 'none';
    errorMessage.style.display = 'none';
}

function submitPatient() {
    const name = document.getElementById("pname").value;
    const age = document.getElementById("page").value;
    const sex = document.getElementById("psex").value;
    const village = document.getElementById("pvillage").value;

    if (!name || !age || !sex || !village) {
        alert("Please fill all fields");
        return;
    }

    // Attach patient info
    storedData.patient = { name, age, sex, village };

    // Hide form
    document.getElementById("patientForm").style.display = "none";

    // Show results now
    displayResults(storedData);
}

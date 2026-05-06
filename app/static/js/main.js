// ============================================
// Sentiment Analysis System - Main JavaScript
// ============================================

document.addEventListener('DOMContentLoaded', function () {

    // ---- Text Input Counter ----
    const textInput = document.getElementById('textInput');
    const wordCount = document.getElementById('wordCount');
    const charCount = document.getElementById('charCount');

    if (textInput && wordCount && charCount) {
        textInput.addEventListener('input', function () {
            const text = this.value.trim();
            const words = text ? text.split(/\s+/).length : 0;
            const chars = this.value.length;

            wordCount.textContent = words;
            charCount.textContent = chars;

            // Change color if approaching limit
            if (chars > 4500) {
                charCount.style.color = '#dc3545';
            } else {
                charCount.style.color = '';
            }
        });
    }

    // ---- Sample Text Buttons ----
    const sampleButtons = document.querySelectorAll('.sample-btn');

    sampleButtons.forEach(function (btn) {
        btn.addEventListener('click', function () {
            const sampleText = this.getAttribute('data-text');
            if (textInput) {
                textInput.value = sampleText;
                textInput.dispatchEvent(new Event('input'));
                textInput.focus();
            }
        });
    });

    // ---- Form Submit Loading ----
    const analysisForm = document.getElementById('analysisForm');
    const analyzeBtn = document.getElementById('analyzeBtn');

    if (analysisForm && analyzeBtn) {
        analysisForm.addEventListener('submit', function () {
            const text = textInput ? textInput.value.trim() : '';

            if (text.length < 3) {
                return;
            }

            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML =
                '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing...';
        });
    }

    // ---- Auto-dismiss alerts after 5 seconds ----
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(function (alert) {
        setTimeout(function () {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });

    console.log('✅ Sentiment Analysis System loaded successfully');
});
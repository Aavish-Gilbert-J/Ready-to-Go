/**
 * Prediction Handler for Template Visualization
 *
 * Handles UI interactions and API calls for template adaptation visualization.
 */

let visualizer;
let currentTemplateData = null;

/**
 * Initialize application on page load
 */
document.addEventListener('DOMContentLoaded', function() {
    console.log('Initializing Template Adaptation Visualizer...');

    // Initialize canvas visualizer
    try {
        visualizer = new TemplateVisualizer('sourceCanvas', 'targetCanvas');
        console.log('✓ Canvas visualizer initialized');
    } catch (error) {
        console.error('Failed to initialize visualizer:', error);
        alert('Failed to initialize visualization. Please refresh the page.');
        return;
    }

    // Load templates and setup event listeners
    loadTemplates();
    setupEventListeners();

    console.log('✓ Application initialized');
});

/**
 * Load available templates from API
 */
function loadTemplates() {
    fetch('/api/templates')
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            const select = document.getElementById('templateSelect');

            data.templates.forEach(templateId => {
                const option = document.createElement('option');
                option.value = templateId;
                option.textContent = templateId;
                select.appendChild(option);
            });

            console.log(`✓ Loaded ${data.templates.length} templates (${data.total_count} total)`);

            // Auto-select first template for convenience
            if (data.templates.length > 0) {
                select.value = data.templates[0];
                loadTemplateDetails();
            }
        })
        .catch(error => {
            console.error('Error loading templates:', error);
            alert('Failed to load templates. Please refresh the page.');
        });
}

/**
 * Setup event listeners for UI elements
 */
function setupEventListeners() {
    document.getElementById('templateSelect').addEventListener('change', loadTemplateDetails);
    document.getElementById('commonSizes').addEventListener('change', applyCommonSize);
    document.getElementById('predictBtn').addEventListener('click', predictAndVisualize);

    // Allow Enter key in dimension inputs to trigger prediction
    document.getElementById('targetWidth').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') predictAndVisualize();
    });
    document.getElementById('targetHeight').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') predictAndVisualize();
    });
}

/**
 * Load and display template details when selected
 */
function loadTemplateDetails() {
    const templateId = document.getElementById('templateSelect').value;

    if (!templateId) {
        document.getElementById('templateInfo').classList.add('d-none');
        return;
    }

    fetch(`/api/template/${templateId}`)
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            const info = document.getElementById('templateInfo');
            info.classList.remove('d-none');
            info.innerHTML = `
                <strong>Template:</strong> ${data.template_id}<br>
                <strong>Theme:</strong> ${data.theme_name || 'N/A'} |
                <strong>Type:</strong> ${data.template_type || 'N/A'}<br>
                <strong>Source Dimensions:</strong> ${data.source_width}×${data.source_height}px (${data.orientation})<br>
                <strong>Elements:</strong> ${data.element_count}
            `;

            console.log('Template details loaded:', data.template_id);
        })
        .catch(error => {
            console.error('Error loading template details:', error);
        });
}

/**
 * Apply common banner size to dimension inputs
 */
function applyCommonSize() {
    const value = document.getElementById('commonSizes').value;

    if (value) {
        const [width, height] = value.split(',');
        document.getElementById('targetWidth').value = parseInt(width);
        document.getElementById('targetHeight').value = parseInt(height);
        console.log(`Applied common size: ${width}×${height}`);
    }
}

/**
 * Predict and visualize template adaptation
 */
function predictAndVisualize() {
    const templateId = document.getElementById('templateSelect').value;
    const targetWidth = parseInt(document.getElementById('targetWidth').value);
    const targetHeight = parseInt(document.getElementById('targetHeight').value);

    // Validation
    if (!templateId) {
        alert('Please select a template');
        return;
    }

    if (!targetWidth || !targetHeight || targetWidth <= 0 || targetHeight <= 0) {
        alert('Please enter valid target dimensions');
        return;
    }

    // Update button state
    const btn = document.getElementById('predictBtn');
    const btnIcon = document.getElementById('btnIcon');
    btn.disabled = true;
    btn.textContent = 'Predicting...';
    btnIcon.textContent = '⏳';

    console.log(`Predicting adaptation: ${templateId} → ${targetWidth}×${targetHeight}`);

    // Make API call
    fetch('/api/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            template_id: templateId,
            target_width: targetWidth,
            target_height: targetHeight
        })
    })
    .then(response => {
        if (!response.ok) {
            return response.json().then(err => {
                throw new Error(err.error || 'Prediction failed');
            });
        }
        return response.json();
    })
    .then(data => {
        currentTemplateData = data;
        console.log('Prediction successful:', data);

        // Render visualizations
        const sourceScale = visualizer.renderSourceTemplate(data);
        const targetScale = visualizer.renderTargetTemplate(data);

        // Update info displays
        updateSourceInfo(data, sourceScale);
        updateTargetInfo(data, targetScale);

        // Reset button
        btn.disabled = false;
        btnIcon.textContent = '🎯';
        btn.innerHTML = '<span id="btnIcon">🎯</span> Predict & Visualize';

        console.log('✓ Visualization complete');
    })
    .catch(error => {
        console.error('Prediction error:', error);
        alert(`Prediction failed: ${error.message}`);

        // Reset button
        btn.disabled = false;
        btnIcon.textContent = '🎯';
        btn.innerHTML = '<span id="btnIcon">🎯</span> Predict & Visualize';
    });
}

/**
 * Update source template info display
 */
function updateSourceInfo(data, scale) {
    const info = document.getElementById('sourceInfo');
    const elemCount = data.source_elements.filter(e =>
        e.source_x !== null && e.source_x !== undefined
    ).length;

    info.innerHTML = `
        <strong>Dimensions:</strong> ${data.source_template.width}×${data.source_template.height}px |
        <strong>Orientation:</strong> ${data.source_template.orientation} |
        <strong>Scale:</strong> ${(scale * 100).toFixed(0)}% |
        <strong>Elements Rendered:</strong> ${elemCount}/${data.source_elements.length}
    `;
}

/**
 * Update target template info display
 */
function updateTargetInfo(data, scale) {
    const info = document.getElementById('targetInfo');

    // Count prediction methods
    const methodCounts = {
        xgboost_primary: 0,
        relative_fallback: 0,
        rule_based: 0
    };

    data.predictions.forEach(pred => {
        methodCounts[pred.method] = (methodCounts[pred.method] || 0) + 1;
    });

    info.innerHTML = `
        <strong>Dimensions:</strong> ${data.target_template.width}×${data.target_template.height}px |
        <strong>Orientation:</strong> ${data.target_template.orientation} |
        <strong>Scale:</strong> ${(scale * 100).toFixed(0)}%<br>
        <strong>Predictions:</strong> ${data.predictions.length} elements |
        <strong>XGBoost:</strong> ${methodCounts.xgboost_primary} |
        <strong>Fallback:</strong> ${methodCounts.relative_fallback + methodCounts.rule_based}
    `;
}

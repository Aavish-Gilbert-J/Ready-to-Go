/**
 * Canvas Renderer for Template Visualization
 *
 * Draws bounding boxes for template elements on HTML5 canvas.
 * Supports color-coding by element type and dashed borders for fallback methods.
 */

class TemplateVisualizer {
    constructor(sourceCanvasId, targetCanvasId) {
        this.sourceCanvas = document.getElementById(sourceCanvasId);
        this.targetCanvas = document.getElementById(targetCanvasId);

        if (!this.sourceCanvas || !this.targetCanvas) {
            throw new Error('Canvas elements not found');
        }

        this.sourceCtx = this.sourceCanvas.getContext('2d');
        this.targetCtx = this.targetCanvas.getContext('2d');

        // Element type colors (matching backend config)
        this.elementColors = {
            'container': '#3498db',  // Blue
            'text': '#2ecc71',       // Green
            'image': '#e74c3c',      // Red
            'shape': '#9b59b6',      // Purple
            'button': '#f39c12'      // Orange
        };

        this.maxCanvasWidth = 800;
        this.maxCanvasHeight = 600;
    }

    /**
     * Render source template with actual bounding boxes
     */
    renderSourceTemplate(templateData) {
        const canvas = this.sourceCanvas;
        const ctx = this.sourceCtx;

        const sourceWidth = templateData.source_template.width;
        const sourceHeight = templateData.source_template.height;

        // Calculate scale to fit canvas
        const scale = Math.min(
            this.maxCanvasWidth / sourceWidth,
            this.maxCanvasHeight / sourceHeight,
            1.0  // Don't upscale
        );

        canvas.width = sourceWidth * scale;
        canvas.height = sourceHeight * scale;

        // Clear and draw background
        ctx.fillStyle = '#f8f9fa';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Draw border
        ctx.strokeStyle = '#dee2e6';
        ctx.lineWidth = 2;
        ctx.strokeRect(0, 0, canvas.width, canvas.height);

        // Draw template dimensions label
        this.drawDimensionsLabel(ctx, sourceWidth, sourceHeight, 'Source');

        // Draw elements
        let renderedCount = 0;
        templateData.source_elements.forEach(elem => {
            // Skip elements without coordinates
            if (elem.source_x === null || elem.source_x === undefined ||
                elem.source_y === null || elem.source_y === undefined) {
                return;
            }

            const color = this.elementColors[elem.element_type] || '#000';
            this.drawBoundingBox(
                ctx,
                elem.source_x * scale,
                elem.source_y * scale,
                (elem.source_width_elem || 50) * scale,
                (elem.source_height_elem || 50) * scale,
                color,
                elem.element_id,
                false  // Not dashed
            );
            renderedCount++;
        });

        console.log(`Rendered ${renderedCount} source elements`);
        return scale;
    }

    /**
     * Render target template with predicted bounding boxes
     */
    renderTargetTemplate(templateData) {
        const canvas = this.targetCanvas;
        const ctx = this.targetCtx;

        const targetWidth = templateData.target_template.width;
        const targetHeight = templateData.target_template.height;

        // Calculate scale
        const scale = Math.min(
            this.maxCanvasWidth / targetWidth,
            this.maxCanvasHeight / targetHeight,
            1.0
        );

        canvas.width = targetWidth * scale;
        canvas.height = targetHeight * scale;

        // Clear and draw background
        ctx.fillStyle = '#f8f9fa';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Draw border
        ctx.strokeStyle = '#dee2e6';
        ctx.lineWidth = 2;
        ctx.strokeRect(0, 0, canvas.width, canvas.height);

        // Draw template dimensions label
        this.drawDimensionsLabel(ctx, targetWidth, targetHeight, 'Target');

        // Draw predicted elements
        let methodCounts = { xgboost_primary: 0, relative_fallback: 0, rule_based: 0 };

        templateData.predictions.forEach(pred => {
            const color = this.elementColors[pred.element_type] || '#000';
            const isDashed = pred.method !== 'xgboost_primary';

            // Track method usage
            methodCounts[pred.method] = (methodCounts[pred.method] || 0) + 1;

            // Find original element for dimensions (use scaled dimensions)
            const sourceElem = templateData.source_elements.find(e => e.element_id === pred.element_id);

            // Scale element dimensions proportionally
            const sourceScale = targetWidth / templateData.source_template.width;
            const width = sourceElem?.source_width_elem ? sourceElem.source_width_elem * sourceScale * scale : 50 * scale;
            const height = sourceElem?.source_height_elem ? sourceElem.source_height_elem * sourceScale * scale : 50 * scale;

            this.drawBoundingBox(
                ctx,
                pred.target_x * scale,
                pred.target_y * scale,
                width,
                height,
                color,
                `${pred.element_id}`,
                isDashed
            );
        });

        console.log('Prediction methods:', methodCounts);
        return scale;
    }

    /**
     * Draw a bounding box with label
     */
    drawBoundingBox(ctx, x, y, width, height, color, label, isDashed = false) {
        // Draw rectangle
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;

        if (isDashed) {
            ctx.setLineDash([5, 5]);
        } else {
            ctx.setLineDash([]);
        }

        ctx.strokeRect(x, y, width, height);

        // Draw semi-transparent fill
        ctx.fillStyle = color + '30';  // 30 = ~19% opacity
        ctx.fillRect(x, y, width, height);

        // Draw label
        ctx.fillStyle = color;
        ctx.font = 'bold 11px Arial';

        // Measure text for background
        const textMetrics = ctx.measureText(label);
        const labelPadding = 4;
        const labelHeight = 16;

        // Background for label (white with slight transparency)
        ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
        ctx.fillRect(
            x + 2,
            y + 2,
            textMetrics.width + (labelPadding * 2),
            labelHeight
        );

        // Label text
        ctx.fillStyle = color;
        ctx.fillText(label, x + 2 + labelPadding, y + 2 + 12);

        // Reset line dash
        ctx.setLineDash([]);
    }

    /**
     * Draw dimensions label in corner
     */
    drawDimensionsLabel(ctx, width, height, type) {
        ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
        ctx.font = 'bold 12px Arial';
        const text = `${type}: ${width}×${height}px`;
        const textMetrics = ctx.measureText(text);

        // Background
        ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.fillRect(ctx.canvas.width - textMetrics.width - 20, 10, textMetrics.width + 10, 20);

        // Text
        ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
        ctx.fillText(text, ctx.canvas.width - textMetrics.width - 15, 25);
    }

    /**
     * Clear both canvases
     */
    clear() {
        this.sourceCtx.clearRect(0, 0, this.sourceCanvas.width, this.sourceCanvas.height);
        this.targetCtx.clearRect(0, 0, this.targetCanvas.width, this.targetCanvas.height);
    }
}

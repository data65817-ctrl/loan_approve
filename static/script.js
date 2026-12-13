const form = document.getElementById("loan-form");
const submitButton = document.getElementById("submit-btn");
const resultCard = document.getElementById("result-card");
const resultTitle = document.getElementById("result-title");
const resultMessage = document.getElementById("result-message");
const probabilityBar = document.getElementById("probability-bar");
const probabilityText = document.getElementById("probability-text");
const riskLevel = document.getElementById("risk-level");
const dtiText = document.getElementById("dti-text");
const ltiText = document.getElementById("lti-text");
const errorMessage = document.getElementById("error-message");

const numberFields = new Set([
    "age",
    "annual_income",
    "employment_length",
    "credit_score",
    "existing_debt",
    "loan_amount",
    "loan_term_months",
    "num_credit_cards",
    "late_payments",
    "defaults",
    "dependents",
]);

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    errorMessage.classList.add("hidden");
    resultCard.classList.add("hidden");

    const formData = new FormData(form);
    const payload = {};

    for (const [key, value] of formData.entries()) {
        payload[key] = numberFields.has(key) ? Number(value) : value;
    }

    submitButton.disabled = true;
    submitButton.textContent = "Evaluating...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || "Prediction failed.");
        }

        const data = await response.json();
        showResult(data);
    } catch (error) {
        errorMessage.textContent = error.message;
        errorMessage.classList.remove("hidden");
    } finally {
        submitButton.disabled = false;
        submitButton.textContent = "Check Approval";
    }
});

function showResult(data) {
    resultCard.classList.remove("hidden", "approved", "rejected");
    resultCard.classList.add(data.approved ? "approved" : "rejected");

    resultTitle.textContent = data.decision;
    resultMessage.textContent = data.message;

    const probabilityPercent = (data.approval_probability * 100).toFixed(1);

    probabilityText.textContent = `${probabilityPercent}%`;
    riskLevel.textContent = data.risk_level;

    dtiText.textContent = `${(data.debt_to_income * 100).toFixed(1)}%`;
    ltiText.textContent = `${(data.loan_to_income * 100).toFixed(1)}%`;

    probabilityBar.style.width = `${probabilityPercent}%`;

    resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}
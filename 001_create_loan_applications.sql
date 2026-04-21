-- Create loan_applications table to store user submissions and predictions
CREATE TABLE IF NOT EXISTS loan_applications (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  
  -- Applicant information
  full_name TEXT NOT NULL,
  email TEXT NOT NULL,
  
  -- Loan details
  income DECIMAL(12, 2) NOT NULL,
  age INTEGER NOT NULL CHECK (age >= 18 AND age <= 100),
  credit_score INTEGER NOT NULL CHECK (credit_score >= 300 AND credit_score <= 850),
  loan_amount DECIMAL(12, 2) NOT NULL,
  employment_status TEXT NOT NULL CHECK (employment_status IN ('employed', 'self_employed', 'unemployed', 'retired')),
  
  -- Prediction results
  prediction_result TEXT CHECK (prediction_result IN ('approved', 'rejected')),
  approval_probability DECIMAL(5, 4),
  
  -- Metadata
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create index for faster queries
CREATE INDEX IF NOT EXISTS idx_loan_applications_email ON loan_applications(email);
CREATE INDEX IF NOT EXISTS idx_loan_applications_created_at ON loan_applications(created_at DESC);

-- Enable RLS (but allow public access for this demo - no auth required)
ALTER TABLE loan_applications ENABLE ROW LEVEL SECURITY;

-- Policy to allow all operations (since we're not using auth for this demo)
CREATE POLICY "Allow all operations on loan_applications" ON loan_applications
  FOR ALL
  USING (true)
  WITH CHECK (true);

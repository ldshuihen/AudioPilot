use serde::Serialize;

use crate::error::{AppError, AppResult};

const SERVICE_NAME: &str = "com.audiopilot.desktop";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretSlot {
    QwenApiKey,
    DeepSeekApiKey,
    NativeAudioApiKey,
    AsrApiKey,
    LlmApiKey,
    TtsApiKey,
}

impl SecretSlot {
    pub fn key_name(self) -> &'static str {
        match self {
            Self::QwenApiKey => "qwen_api_key",
            Self::DeepSeekApiKey => "deepseek_api_key",
            Self::NativeAudioApiKey => "native_api_key",
            Self::AsrApiKey => "asr_api_key",
            Self::LlmApiKey => "llm_api_key",
            Self::TtsApiKey => "tts_api_key",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qwen_api_key" => Some(Self::QwenApiKey),
            "deepseek_api_key" => Some(Self::DeepSeekApiKey),
            "native_api_key" => Some(Self::NativeAudioApiKey),
            "asr_api_key" => Some(Self::AsrApiKey),
            "llm_api_key" => Some(Self::LlmApiKey),
            "tts_api_key" => Some(Self::TtsApiKey),
            _ => None,
        }
    }

    fn env_fallbacks(self) -> &'static [&'static str] {
        match self {
            Self::QwenApiKey => &["DASHSCOPE_API_KEY", "QWEN_API_KEY"],
            Self::DeepSeekApiKey => &["DEEPSEEK_API_KEY"],
            Self::NativeAudioApiKey => &["GEMINI_API_KEY", "OPENAI_API_KEY"],
            Self::AsrApiKey => &["OPENAI_API_KEY", "GROQ_API_KEY"],
            Self::LlmApiKey => &["OPENAI_API_KEY", "DEEPSEEK_API_KEY"],
            Self::TtsApiKey => &["DASHSCOPE_API_KEY", "OPENAI_API_KEY"],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SecretStatus {
    pub slot: String,
    pub is_set: bool,
    pub masked_preview: Option<String>,
    pub source: String, // "keyring" | "env" | "none"
}

/// Secure OS Credential Manager store (Windows Credential Manager / macOS Keychain / Linux Secret Service).
pub struct SecretStore;

impl SecretStore {
    pub fn set(slot: SecretSlot, secret: &str) -> AppResult<()> {
        let entry = keyring::Entry::new(SERVICE_NAME, slot.key_name())
            .map_err(|e| AppError::Secret(format!("Keyring init failed: {e}")))?;
        let trimmed = secret.trim();
        if trimmed.is_empty() {
            let _ = entry.delete_credential();
            return Ok(());
        }
        entry
            .set_password(trimmed)
            .map_err(|e| AppError::Secret(format!("Failed storing secret in OS keyring: {e}")))?;
        Ok(())
    }

    pub fn delete(slot: SecretSlot) -> AppResult<()> {
        let entry = keyring::Entry::new(SERVICE_NAME, slot.key_name())
            .map_err(|e| AppError::Secret(format!("Keyring init failed: {e}")))?;
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
            Err(e) => Err(AppError::Secret(format!("Failed deleting secret: {e}"))),
        }
    }

    /// Reads secret from OS Keyring first, falling back to process environment variables.
    pub fn get(slot: SecretSlot) -> Option<String> {
        if let Ok(entry) = keyring::Entry::new(SERVICE_NAME, slot.key_name()) {
            if let Ok(pw) = entry.get_password() {
                if !pw.trim().is_empty() {
                    return Some(pw);
                }
            }
        }
        for &env_key in slot.env_fallbacks() {
            if let Ok(val) = std::env::var(env_key) {
                if !val.trim().is_empty() {
                    return Some(val);
                }
            }
        }
        None
    }

    /// Returns masked status of all credential slots without leaking full secrets to the UI.
    pub fn status_all() -> Vec<SecretStatus> {
        let slots = [
            SecretSlot::QwenApiKey,
            SecretSlot::DeepSeekApiKey,
            SecretSlot::NativeAudioApiKey,
            SecretSlot::AsrApiKey,
            SecretSlot::LlmApiKey,
            SecretSlot::TtsApiKey,
        ];
        slots.into_iter().map(Self::status_one).collect()
    }

    pub fn status_one(slot: SecretSlot) -> SecretStatus {
        if let Ok(entry) = keyring::Entry::new(SERVICE_NAME, slot.key_name()) {
            if let Ok(pw) = entry.get_password() {
                if !pw.trim().is_empty() {
                    return SecretStatus {
                        slot: slot.key_name().to_string(),
                        is_set: true,
                        masked_preview: Some(mask_secret(&pw)),
                        source: "keyring".to_string(),
                    };
                }
            }
        }
        for &env_key in slot.env_fallbacks() {
            if let Ok(val) = std::env::var(env_key) {
                if !val.trim().is_empty() {
                    return SecretStatus {
                        slot: slot.key_name().to_string(),
                        is_set: true,
                        masked_preview: Some(mask_secret(&val)),
                        source: format!("env:{env_key}"),
                    };
                }
            }
        }
        SecretStatus {
            slot: slot.key_name().to_string(),
            is_set: false,
            masked_preview: None,
            source: "none".to_string(),
        }
    }
}

pub fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 8 {
        return "****".to_string();
    }
    let prefix: String = chars[..4].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}••••{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_secret() {
        assert_eq!(mask_secret("short"), "****");
        assert_eq!(mask_secret("sk-proj-1234567890abcd"), "sk-p••••abcd");
    }
}

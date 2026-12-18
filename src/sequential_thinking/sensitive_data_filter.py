import logging
import re


class SensitiveDataFilter(logging.Filter):
    # Define a list of keys that values are sensitive data
    SENSITIVE_KEYS = (
        "credentials",
        "authorization",
        "token",
        "password",
        "access_token",
        "api_key",
    )
    # Matches key=value pairs whose value must be masked; the key name is
    # captured so the replacement can keep it ("token=******", not a rewrite).
    TOKEN_PATTERN = r"(token|api_key)=([^;]+)"
    # Payload substituted for a record when masking itself fails (fail-closed).
    MASK_PLACEHOLDER = "[log record masked: filter error]"

    def filter(self, record):
        try:
            record.args = self.mask_sensitive_args(record.args)
            record.msg = self.mask_sensitive_msg(record.msg)
            return True
        except Exception:
            # Fail closed: when masking breaks, the record must never escape
            # with potentially unmasked content. Replace the payload with a
            # generic placeholder and log the failure loudly.
            logging.getLogger(__name__).warning(
                "SensitiveDataFilter failed to mask a log record; the record "
                "was replaced with a placeholder to prevent secret leakage.",
                exc_info=True,
            )
            record.msg = self.MASK_PLACEHOLDER
            record.args = ()
            return True

    def mask_sensitive_args(self, args):
        if args is None:
            return None
        if isinstance(args, dict):
            new_args = args.copy()
            for key in args.keys():
                if key.lower() in self.SENSITIVE_KEYS:
                    new_args[key] = "******"
                else:
                    # mask sensitive data in dict values
                    new_args[key] = self.mask_sensitive_msg(args[key])
            return new_args
        # when there are multi arg in record.args
        return tuple([self.mask_sensitive_msg(arg) for arg in args])

    def mask_sensitive_msg(self, message):
        # mask sensitive data in multi record.args
        if isinstance(message, dict):
            return self.mask_sensitive_args(message)
        if isinstance(message, str):
            # Keep the matched key name; mask only its value.
            return re.sub(self.TOKEN_PATTERN, r"\1=******", message)
        return message

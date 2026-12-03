#!/usr/bin/env python3
"""
Triton Inference Server client for the 'porpoise' model.
Uses the generate endpoint for vLLM models with decoupled transaction policy.
Model: lexu14/porpoise1 (3.8B parameter text generation model)
Server: https://xdddev.chtc.io/triton

The client is a thread-safe transport with a single inference method,
``generate``. It deliberately owns no concurrency: callers (the relevance
pipeline, the benchmark tool) submit ``generate`` calls to their own thread
pool, which lets them interleave submission with other work such as PubMed
fetching. Size the connection pool to match with ``max_concurrency``.
"""

import json
import logging
import traceback

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class TritonBatchFailureError(RuntimeError):
    """Raised when every Triton request in a run fails, indicating the server is down or unreachable."""
    pass


class TritonClient:
    """Thread-safe client for sending inference requests to a Triton server.

    - Connection pooling sized to ``max_concurrency``, so every concurrent
      caller thread reuses a kept-alive connection.
    - Automatic retry with exponential backoff on 429/502/503/504.
    - ``generate`` never raises on request failure; it returns a dict with an
      ``error`` key so a concurrent caller can count failures and carry on.
    """

    DEFAULT_SERVER_URL = "https://xdddev.chtc.io/triton"
    DEFAULT_MODEL_NAME = "porpoise"
    DEFAULT_MAX_CONCURRENCY = 10
    DEFAULT_CONNECT_TIMEOUT = 30  # seconds
    DEFAULT_READ_TIMEOUT = 300  # seconds (5 minutes for long inference)
    DEFAULT_MAX_RETRIES = 3

    def __init__(self, server_url: str = None, model_name: str = None,
                 temperature: float = None,
                 top_p: float = None,
                 max_tokens: int = None,
                 max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
                 max_retries: int = DEFAULT_MAX_RETRIES,
                 connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
                 read_timeout: float = DEFAULT_READ_TIMEOUT):
        """
        Args:
            server_url: Base URL of the Triton server (defaults to DEFAULT_SERVER_URL)
            model_name: Name of the model to use for inference (defaults to DEFAULT_MODEL_NAME)
            temperature: Sampling temperature for generation
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens to generate
            max_concurrency: Most ``generate`` calls the caller will run at
                once; sizes the connection pool so none of them has to open
                a fresh connection (default: 10)
            max_retries: Maximum number of retry attempts for failed requests (default: 3)
            connect_timeout: Timeout for establishing connection in seconds (default: 30)
            read_timeout: Timeout for reading response in seconds (default: 300)
        """
        self.server_url = (server_url or self.DEFAULT_SERVER_URL).rstrip('/')
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.generate_url = f"{self.server_url}/v2/models/{self.model_name}/generate"
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.max_concurrency = max_concurrency

        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        self.session = requests.Session()

        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 502, 503, 504],
            allowed_methods=["GET", "POST"],
            raise_on_status=False,
        )

        # pool_maxsize is the number of kept-alive connections per host; it
        # must cover every concurrent caller or urllib3 discards and reopens.
        adapter = HTTPAdapter(
            pool_maxsize=max_concurrency,
            max_retries=retry_strategy,
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        logger.debug(f"TritonClient initialized with connection pool (size={max_concurrency}), "
                     f"retries={max_retries}, timeouts=({connect_timeout}s, {read_timeout}s)")

    @property
    def _default_sampling_params(self) -> dict:
        """Build the default sampling parameters from instance attributes."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }

    def check_server_health(self) -> bool:
        """Check if the Triton server is ready."""
        try:
            response = self.session.get(
                f"{self.server_url}/v2/health/ready",
                timeout=(self.connect_timeout, self.read_timeout)
            )
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            logger.error(f"Error checking server health: {e}")
            return False

    def generate(self, text_input: str, sampling_parameters: dict = None) -> dict:
        """
        Send one generation request to the Triton server (vLLM backend).

        Safe to call from many threads at once.

        Args:
            text_input: The input text/prompt for generation
            sampling_parameters: Dict of sampling params (temperature, top_p, max_tokens, etc.)
                                 If None, uses the parameters set at initialization

        Returns:
            The server's response dict (the generated text is under
            ``text_output``), or a dict with an ``error`` key on failure
        """
        if sampling_parameters is None:
            sampling_parameters = self._default_sampling_params

        payload = {
            "text_input": text_input,
            "sampling_parameters": json.dumps(sampling_parameters),
            # The vLLM backend defaults to echoing the prompt ahead of the
            # completion; callers expect text_output to be the completion only.
            "exclude_input_in_output": True,
        }

        try:
            response = self.session.post(
                self.generate_url,
                json=payload,
                timeout=(self.connect_timeout, self.read_timeout),
            )
            response.raise_for_status()
            result = response.json()
            logger.debug(f"Triton raw response (truncated): {str(result)[:500]}")
            return result

        except requests.exceptions.Timeout as e:
            error_msg = f"Request timeout after {self.connect_timeout}s (connect) / {self.read_timeout}s (read)"
            logger.error(f"{error_msg}: {e}")
            logger.debug(f"Failed prompt (first 200 chars): {text_input[:200]}...")
            return {"error": "timeout", "error_message": error_msg}
        except requests.exceptions.RequestException as e:
            error_msg = f"Request failed: {type(e).__name__}"
            status = None
            body = ""
            logger.error(f"{error_msg}: {e}")
            if getattr(e, 'response', None) is not None:
                status = e.response.status_code
                body = e.response.text[:500]
                logger.error(f"Response status: {status}")
                logger.error(f"Response text: {body}")
            logger.debug(f"Failed prompt (first 200 chars): {text_input[:200]}...")
            logger.debug(f"Traceback: {traceback.format_exc()}")
            return {
                "error": "request_failed",
                "error_message": error_msg,
                "status_code": status,
                "response_body": body,
            }

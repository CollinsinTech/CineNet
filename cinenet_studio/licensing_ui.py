from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit,
    QMessageBox, QFileDialog, QFrame, QWidget, QGridLayout
)

from cinenet_studio.licensing import (
    LicenseError, verify_token, save_license_record, license_status, delete_stored_license
)

PURCHASE_URL = "https://cinenet.studio"  # informational placeholder; offline activation still works


def _logo_pixmap(size: int = 72) -> QPixmap | None:
    logo = Path(__file__).resolve().parent / "assets" / "cinenet_logo.png"
    if logo.exists():
        pix = QPixmap(str(logo))
        if not pix.isNull():
            return pix.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return None


class ActivationDialog(QDialog):
    def __init__(self, parent=None, *, can_cancel: bool = False, show_current_status: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Activate CineNet Studio")
        self.setModal(True)
        self.setMinimumWidth(680)
        self.activated_payload = None
        self._can_cancel = can_cancel

        icon_pix = _logo_pixmap(64)
        if icon_pix:
            self.setWindowIcon(QIcon(icon_pix))

        self.setStyleSheet("""
            QDialog { background: #0f1216; color: #e6ebf2; }
            QLabel { color: #e6ebf2; font-family: 'Segoe UI'; }
            QLabel#title { font-size: 24px; font-weight: 700; color: #f5f8fc; }
            QLabel#subtitle { font-size: 11px; color: #98a8b7; letter-spacing: 1px; }
            QLabel#hint { color: #9aa8b8; font-size: 10pt; }
            QLabel#status { color: #9fd3ff; font-size: 10pt; padding: 8px; background: #141a21; border: 1px solid #2a3440; border-radius: 6px; }
            QTextEdit {
                background: #12171d; color: #eef3f8; border: 1px solid #34414f;
                border-radius: 8px; padding: 10px; font-family: Consolas, 'Segoe UI'; font-size: 10pt;
            }
            QTextEdit:focus { border: 1px solid #3f8fd8; }
            QPushButton {
                background: #2a313b; border: 1px solid #3a4350; border-radius: 6px;
                padding: 9px 16px; color: #eef3f8; font-weight: 600;
            }
            QPushButton:hover { background: #343d4a; border-color: #4a596c; }
            QPushButton#primary { background: #1a73c9; border: 1px solid #2a86df; color: white; }
            QPushButton#primary:hover { background: #2584dc; }
            QPushButton#ghost { background: transparent; border: 1px solid #3a4350; color: #d7e1ec; }
            QFrame#card { background: #151a20; border: 1px solid #252d37; border-radius: 12px; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(16)

        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)
        card_layout.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(14)
        logo_label = QLabel()
        if icon_pix:
            logo_label.setPixmap(icon_pix)
        logo_label.setFixedSize(72, 72)
        header.addWidget(logo_label, 0, Qt.AlignTop)

        title_box = QVBoxLayout()
        title_box.setSpacing(4)
        subtitle = QLabel("CINENET STUDIO")
        subtitle.setObjectName("subtitle")
        title = QLabel("Activate CineNet Studio")
        title.setObjectName("title")
        hint = QLabel("Enter your activation token to unlock CineNet Studio on this computer. Activation is verified offline.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        title_box.addWidget(subtitle)
        title_box.addWidget(title)
        title_box.addWidget(hint)
        header.addLayout(title_box, 1)
        card_layout.addLayout(header)

        self.token_input = QTextEdit()
        self.token_input.setPlaceholderText("Paste activation token here...")
        self.token_input.setMinimumHeight(140)
        card_layout.addWidget(self.token_input)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        self.import_button = QPushButton("Import License File")
        self.import_button.setObjectName("ghost")
        self.import_button.clicked.connect(self.import_license_file)
        buttons.addWidget(self.import_button)

        self.purchase_button = QPushButton("Purchase / License Info")
        self.purchase_button.setObjectName("ghost")
        self.purchase_button.clicked.connect(self.open_purchase_info)
        buttons.addWidget(self.purchase_button)

        buttons.addStretch()

        if self._can_cancel:
            self.cancel_button = QPushButton("Close")
            self.cancel_button.clicked.connect(self.reject)
            buttons.addWidget(self.cancel_button)

        self.activate_button = QPushButton("Activate")
        self.activate_button.setObjectName("primary")
        self.activate_button.clicked.connect(self.activate_token)
        buttons.addWidget(self.activate_button)
        card_layout.addLayout(buttons)

        self.status_label = QLabel()
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        if show_current_status:
            self.refresh_status()
        else:
            self.status_label.hide()
        card_layout.addWidget(self.status_label)

        root.addWidget(card)

    def refresh_status(self):
        st = license_status()
        if st.get("licensed"):
            expiry = "Lifetime" if st.get("lifetime") else (st.get("expires_at") or "N/A")
            self.status_label.setText(
                f"Status: Active | Licensed to: {st.get('customer_name','')} <{st.get('customer_email','')}> | "
                f"Type: {st.get('license_type','')} | Expires: {expiry}"
            )
        else:
            self.status_label.setText("Status: Not activated. A valid activation token is required to use CineNet Studio.")

    def import_license_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import License File", str(Path.home()), "License files (*.txt *.lic *.json);;All files (*.*)")
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
            # accept plain token file or JSON with token field
            if text.startswith("{"):
                import json
                obj = json.loads(text)
                token = obj.get("token") or obj.get("activation_token") or ""
                if not token:
                    raise ValueError("JSON license file does not contain a 'token' field.")
                text = str(token).strip()
            self.token_input.setPlainText(text)
            self.status_label.setText(f"Loaded license file: {Path(path).name}. Click Activate to verify.")
        except Exception as exc:
            QMessageBox.warning(self, "Import failed", f"Could not read license file:\n{exc}")

    def open_purchase_info(self):
        # Offline-safe informational message; opens URL only if user clicks and system has browser.
        msg = QMessageBox(self)
        msg.setWindowTitle("CineNet Studio License")
        msg.setIcon(QMessageBox.Information)
        msg.setText("CineNet Studio requires a valid activation token.")
        msg.setInformativeText(
            "To purchase or request a license, contact your CineNet Studio distributor or visit the product website.\n\n"
            "If you already have a token, paste it into the activation field and click Activate. "
            "Activation works completely offline."
        )
        open_btn = msg.addButton("Open Website", QMessageBox.ActionRole)
        msg.addButton(QMessageBox.Close)
        msg.exec()
        if msg.clickedButton() == open_btn:
            QDesktopServices.openUrl(QUrl(PURCHASE_URL))

    def activate_token(self):
        token = self.token_input.toPlainText().strip()
        if not token:
            QMessageBox.warning(self, "Activation required", "Please paste an activation token.")
            return
        try:
            payload = verify_token(token)
            save_license_record(token, payload)
            self.activated_payload = payload
            self.refresh_status()
            QMessageBox.information(self, "Activation successful", f"CineNet Studio has been activated for {payload['customer_name']}.")
            self.accept()
        except LicenseError as exc:
            QMessageBox.critical(self, "Activation failed", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Activation failed", f"Could not activate license:\n{exc}")


class LicenseInfoDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("License Information")
        self.setModal(True)
        self.setMinimumWidth(560)
        pix = _logo_pixmap(48)
        if pix:
            self.setWindowIcon(QIcon(pix))
        self.setStyleSheet("""
            QDialog { background: #0f1216; color: #e6ebf2; }
            QLabel { color: #e6ebf2; font-family: 'Segoe UI'; font-size: 10pt; }
            QLabel#title { font-size: 18px; font-weight: 700; }
            QLabel#muted { color: #98a8b7; }
            QFrame#card { background: #151a20; border: 1px solid #252d37; border-radius: 10px; }
            QPushButton { background: #2a313b; border: 1px solid #3a4350; border-radius: 6px; padding: 8px 14px; color: #eef3f8; font-weight: 600; }
            QPushButton:hover { background: #343d4a; }
            QPushButton#danger { background: #5a2328; border: 1px solid #7a3038; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)
        title = QLabel("License Information")
        title.setObjectName("title")
        root.addWidget(title)

        self.card = QFrame()
        self.card.setObjectName("card")
        self.grid = QGridLayout(self.card)
        self.grid.setContentsMargins(16, 16, 16, 16)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(8)
        root.addWidget(self.card)

        btns = QHBoxLayout()
        self.deactivate_btn = QPushButton("Deactivate License")
        self.deactivate_btn.setObjectName("danger")
        self.deactivate_btn.clicked.connect(self.deactivate)
        btns.addWidget(self.deactivate_btn)
        btns.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        btns.addWidget(close)
        root.addLayout(btns)
        self.refresh()

    def refresh(self):
        # clear grid
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        st = license_status()
        rows = [
            ("Status", st.get("status", "")),
            ("Customer name", st.get("customer_name", "") or "-"),
            ("Customer email", st.get("customer_email", "") or "-"),
            ("License ID", st.get("license_id", "") or "-"),
            ("License type", st.get("license_type", "") or "-"),
            ("Activation date", st.get("activated_at", "") or "-"),
            ("Expiration", "Lifetime" if st.get("lifetime") else (st.get("expires_at", "") or "-")),
        ]
        for i, (k, v) in enumerate(rows):
            key = QLabel(k)
            key.setObjectName("muted")
            val = QLabel(str(v))
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            val.setWordWrap(True)
            self.grid.addWidget(key, i, 0)
            self.grid.addWidget(val, i, 1)

    def deactivate(self):
        st = license_status()
        if not st.get("licensed"):
            QMessageBox.information(self, "License", "No active license is stored on this computer.")
            return
        confirm = QMessageBox.question(self, "Deactivate License", "Deactivate this license on this computer? You will need a valid activation token to use CineNet Studio again.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if confirm != QMessageBox.Yes:
            return
        delete_stored_license()
        self.refresh()
        QMessageBox.information(self, "License deactivated", "The local license was removed.")

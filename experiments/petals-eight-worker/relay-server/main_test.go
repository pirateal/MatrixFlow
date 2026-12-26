package main

import (
	"bytes"
	"crypto/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/peer"
	ma "github.com/multiformats/go-multiaddr"
)

func newTestPeerID(t *testing.T) peer.ID {
	t.Helper()
	_, publicKey, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		t.Fatalf("generate test peer key: %v", err)
	}
	id, err := peer.IDFromPublicKey(publicKey)
	if err != nil {
		t.Fatalf("derive test peer ID: %v", err)
	}
	return id
}

func TestParsePeerACLRequiresExplicitPolicy(t *testing.T) {
	if _, err := parsePeerACL(""); err == nil {
		t.Fatal("empty peer allow-list must be rejected")
	}

	acl, err := parsePeerACL("*")
	if err != nil {
		t.Fatalf("explicit allow-all policy rejected: %v", err)
	}
	if !acl.allowAll || !acl.contains("any-peer") {
		t.Fatal("explicit '*' policy should allow every peer")
	}
}

func TestPeerACLRestrictsBothCircuitEndpoints(t *testing.T) {
	allowed := newTestPeerID(t)
	denied := newTestPeerID(t)

	acl, err := parsePeerACL(allowed.String())
	if err != nil {
		t.Fatalf("parse peer allow-list: %v", err)
	}
	if !acl.AllowReserve(allowed, nil) {
		t.Fatal("listed peer should be allowed to reserve")
	}
	if acl.AllowReserve(denied, nil) {
		t.Fatal("unlisted peer should not be allowed to reserve")
	}
	if !acl.AllowConnect(allowed, nil, allowed) {
		t.Fatal("listed source and destination should be allowed")
	}
	if acl.AllowConnect(allowed, nil, denied) || acl.AllowConnect(denied, nil, allowed) {
		t.Fatal("a circuit with an unlisted endpoint should be denied")
	}
}

func TestLoadOrCreateIdentityPersistsAcrossStarts(t *testing.T) {
	path := filepath.Join(t.TempDir(), "identity", "relay-key.bin")

	first, err := loadOrCreateIdentity(path)
	if err != nil {
		t.Fatalf("create relay identity: %v", err)
	}
	second, err := loadOrCreateIdentity(path)
	if err != nil {
		t.Fatalf("reload relay identity: %v", err)
	}

	firstBytes, err := crypto.MarshalPrivateKey(first)
	if err != nil {
		t.Fatalf("marshal first identity: %v", err)
	}
	secondBytes, err := crypto.MarshalPrivateKey(second)
	if err != nil {
		t.Fatalf("marshal second identity: %v", err)
	}
	if !bytes.Equal(firstBytes, secondBytes) {
		t.Fatal("relay identity changed between starts")
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat identity file: %v", err)
	}
	if info.Mode().Perm()&0077 != 0 {
		t.Fatalf("identity file is accessible to group/other: mode %o", info.Mode().Perm())
	}
}

func TestPublicAddressFactoryAddsTCPAndQUIC(t *testing.T) {
	factory, err := publicAddressFactory("8.8.8.8", 4001, 4002)
	if err != nil {
		t.Fatalf("create public address factory: %v", err)
	}

	wildcard, err := ma.NewMultiaddr("/ip4/0.0.0.0/tcp/1234")
	if err != nil {
		t.Fatal(err)
	}
	private, err := ma.NewMultiaddr("/ip4/127.0.0.1/tcp/1234")
	if err != nil {
		t.Fatal(err)
	}

	got := factory([]ma.Multiaddr{wildcard, private})
	seen := make(map[string]bool, len(got))
	for _, addr := range got {
		seen[addr.String()] = true
	}
	if seen[wildcard.String()] {
		t.Fatal("wildcard listen address must not be advertised")
	}
	if !seen[private.String()] {
		t.Fatal("existing non-wildcard address should be preserved")
	}
	if !seen["/ip4/8.8.8.8/tcp/4001"] {
		t.Fatal("public TCP address was not added")
	}
	if !seen["/ip4/8.8.8.8/udp/4002/quic-v1"] {
		t.Fatal("public QUIC address was not added")
	}
}

func TestPublicAddressFactoryRejectsPrivateIP(t *testing.T) {
	if _, err := publicAddressFactory("192.168.1.10", 4001, 4001); err == nil {
		t.Fatal("private public-ip value must be rejected")
	}
}
